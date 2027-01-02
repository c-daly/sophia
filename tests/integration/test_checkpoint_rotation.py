"""Checkpoint rotation at real transaction boundaries, without a model runtime."""

from collections import Counter
from dataclasses import dataclass

from neo4j import Result
import pytest

from sophia.cognition import experience_store
from sophia.cognition.experience_store import (
    Checkpoint,
    CorruptExperienceStore,
    JournalConflictError,
    JournalEntry,
    Neo4jExperienceStore,
    OwnershipError,
)

pytestmark = pytest.mark.integration


def _snapshot(sequence):
    # Five chunks, two full batches and an uneven tail.
    return Checkpoint(sequence, bytes(range(sequence, sequence + 129)))


@pytest.fixture
def rotation(isolated_life, monkeypatch):
    driver, life = isolated_life
    monkeypatch.setattr(experience_store, "_CHUNK_BYTES", 32)
    monkeypatch.setattr(experience_store, "_CHUNK_BATCH", 2)
    store = Neo4jExperienceStore(driver)
    store.claim(life, "owner")
    for sequence in (1, 2, 3):
        store.append(life, "owner", str(sequence), bytes([sequence]))
        store.complete(life, "owner", sequence, bytes([sequence + 10]))
        if sequence < 3:
            store.checkpoint(life, "owner", _snapshot(sequence))
    return driver, life, store


@dataclass
class _Frame:
    active: str
    previous: str
    work: str | None
    chunks: Counter


def _frame(driver, life):
    with driver.session(database="neo4j") as session:
        row = session.run(
            "MATCH (l:SophiaMemoryLife {life_id:$life}) "
            "OPTIONAL MATCH (c:SophiaMemoryChunk {life_id:$life,kind:'payload'}) "
            "WHERE c.record_key STARTS WITH 'checkpoint:' "
            "RETURN l.checkpoint_generation AS active, l.previous_checkpoint_generation AS previous, "
            "coalesce(l.staging_checkpoint_generation,l.retiring_checkpoint_generation) AS work, "
            "collect(c.record_key) AS keys",
            life=life,
        ).single(strict=True)
    return _Frame(
        row["active"],
        row["previous"],
        row["work"],
        Counter(key.removeprefix("checkpoint:") for key in row["keys"]),
    )


def _after_commits(patch, driver, store, observe):
    """Inspect committed state on a separate session, never inside a retryable callback."""
    original = store._owned

    def owned(life, writer, operation):
        result = original(life, writer, operation)
        observe(_frame(driver, life))
        return result

    patch.setattr(store, "_owned", owned)


def test_rotation_commits_bounded_writes_and_deletes_before_and_after_switch(
    rotation, monkeypatch
):
    driver, life, store = rotation
    # An unreferenced chunk without an explicit retirement record is evidence,
    # not part of this rotation.
    store.run_owned(
        life,
        "owner",
        lambda tx: tx.run(
            "CREATE (:SophiaMemoryChunk {life_id:$life,record_key:'checkpoint:unknown', "
            "kind:'payload',position:0,data:$data})",
            life=life,
            data=bytearray(b"untracked"),
        ).consume(),
    )
    before = _frame(driver, life)
    frames = [before]
    with monkeypatch.context() as patch:
        _after_commits(patch, driver, store, frames.append)
        store.checkpoint(life, "owner", _snapshot(3))
    after = frames[-1]
    assert after.previous == before.active
    assert after.work is None
    assert after.chunks == {after.active: 5, after.previous: 5, "unknown": 1}
    changes = []
    for a, b in zip(frames, frames[1:]):
        added = (b.chunks - a.chunks).total()
        removed = (a.chunks - b.chunks).total()
        if added or removed:
            changes.append((added, removed))
        if b.active == before.active:
            assert b.previous == before.previous
            assert b.chunks[before.previous] == 5
        else:
            assert b.active == after.active and b.previous == before.active
            assert b.chunks[after.active] == 5
        if a.active != b.active:
            assert a.chunks == b.chunks
    assert changes == [(2, 0), (2, 0), (1, 0), (0, 2), (0, 2), (0, 1)]
    store.checkpoint(life, "owner", _snapshot(3))
    assert _frame(driver, life) == after


def test_bad_cleanup_pointer_cannot_remove_a_protected_generation(rotation):
    driver, life, store = rotation
    before = _frame(driver, life)
    store.run_owned(
        life,
        "owner",
        lambda tx: tx.run(
            "MATCH (l:SophiaMemoryLife {life_id:$life}) "
            "SET l.retiring_checkpoint_generation=l.previous_checkpoint_generation",
            life=life,
        ).consume(),
    )
    with pytest.raises(CorruptExperienceStore, match="cleanup pointer"):
        store.checkpoint(life, "owner", _snapshot(3))
    assert _frame(driver, life).chunks == before.chunks
    assert store.load(life, "owner", previous=True).checkpoint == _snapshot(1)


def test_verification_and_restore_bound_the_server_result_not_only_bolt_fetch_size(
    rotation, monkeypatch
):
    _, life, store = rotation
    sizes = []
    original = Result.__iter__

    def measure(result):
        if set(result.keys()) == {"position", "data"}:
            rows = list(original(result))
            sizes.append(len(rows))
            yield from rows
        else:
            yield from original(result)

    monkeypatch.setattr(Result, "__iter__", measure)
    store.checkpoint(life, "owner", _snapshot(3))
    # Candidate, fallback, and the copy being retired all require verification.
    assert sum(sizes) == 15
    assert max(sizes) <= 2
    sizes.clear()
    assert store.load(life, "owner").checkpoint == _snapshot(3)
    assert max(sizes) <= 2


def test_file_and_bytes_checkpoints_share_format_and_generation(rotation, tmp_path):
    driver, life, store = rotation
    path = tmp_path / "snapshot.pt"
    path.write_bytes(_snapshot(3).payload)
    store.checkpoint_file(life, "owner", 3, path)
    before = _frame(driver, life)
    path.unlink()
    assert store.load(life, "owner").checkpoint == _snapshot(3)
    store.checkpoint(life, "owner", _snapshot(3))
    assert _frame(driver, life) == before


def test_changed_file_fails_verification_before_publication(
    rotation, tmp_path, monkeypatch
):
    driver, life, store = rotation
    before = _frame(driver, life)
    path = tmp_path / "snapshot.pt"
    path.write_bytes(_snapshot(3).payload)
    original = experience_store._CheckpointRotation._stage

    def mutate(self, generation, payload):
        path.write_bytes(_snapshot(3).payload[::-1])
        original(self, generation, payload)

    monkeypatch.setattr(experience_store._CheckpointRotation, "_stage", mutate)
    with pytest.raises(CorruptExperienceStore):
        store.checkpoint_file(life, "owner", 3, path)
    assert _frame(driver, life).active == before.active
    assert store.load(life, "owner").checkpoint == _snapshot(2)


@pytest.mark.parametrize("from_file", [False, True])
@pytest.mark.parametrize("retiring", [False, True], ids=["staging", "retirement"])
def test_reopening_after_interrupted_batch_preserves_snapshot_suffix_and_retry(
    rotation, monkeypatch, retiring, from_file, tmp_path
):
    driver, life, store = rotation
    before = _frame(driver, life)

    def interrupt(frame):
        if frame.work and frame.chunks[frame.work] == (3 if retiring else 2):
            raise ConnectionError("interrupted after a committed batch")

    with monkeypatch.context() as patch:
        _after_commits(patch, driver, store, interrupt)
        with pytest.raises(ConnectionError, match="committed batch"):
            if from_file:
                path = tmp_path / "snapshot.pt"
                path.write_bytes(_snapshot(3).payload)
                store.checkpoint_file(life, "owner", 3, path)
            else:
                store.checkpoint(life, "owner", _snapshot(3))
    partial = _frame(driver, life)
    assert partial.work is not None
    assert (partial.active != before.active) == retiring
    store.release(life, "owner")
    reopened = Neo4jExperienceStore(driver)
    reopened.claim(life, "successor")
    state = reopened.load(life, "successor")
    covered = 3 if retiring else 2
    assert state.checkpoint == _snapshot(covered)
    assert state.receipts == tuple(
        (i, str(i), bytes([i + 10])) for i in range(1, covered + 1)
    )
    assert state.entries == (
        () if retiring else (JournalEntry(3, "3", b"\x03", b"\x0d"),)
    )
    reopened.checkpoint(life, "successor", _snapshot(3))
    after = _frame(driver, life)
    assert after.work is None
    assert after.chunks == {after.active: 5, before.active: 5}
    assert after.previous == before.active
    if retiring:
        assert after.active == partial.active
    assert reopened.load(life, "successor").checkpoint == _snapshot(3)


@pytest.mark.parametrize("change", ["claim", "admission", "publication"])
def test_checkpoint_cannot_publish_after_losing_its_original_tip(
    rotation, monkeypatch, change
):
    driver, life, store = rotation
    original = experience_store._CheckpointRotation._publish
    rival = Checkpoint(3, b"different checkpoint")

    def interleave(self, *args):
        # The same writer token is deliberately reused to test the original fence.
        monkeypatch.setattr(experience_store._CheckpointRotation, "_publish", original)
        if change == "claim":
            store.release(life, "owner")
            store.claim(life, "owner")
        elif change == "admission":
            store.append(life, "owner", "4", b"pending")
        else:
            store.checkpoint(life, "owner", rival)
        original(self, *args)

    monkeypatch.setattr(experience_store._CheckpointRotation, "_publish", interleave)
    with pytest.raises(OwnershipError if change == "claim" else JournalConflictError):
        store.checkpoint(life, "owner", _snapshot(3))
    current = store.load(life, "owner")
    assert current.checkpoint == (rival if change == "publication" else _snapshot(2))
    if change == "admission":
        assert current.entries[-1] == JournalEntry(4, "4", b"pending", None)


def test_interrupted_retry_revokes_staging_before_deleting_any_chunks(
    rotation, monkeypatch
):
    driver, life, store = rotation
    original = experience_store._CheckpointRotation._publish

    def interrupt(frame):
        if frame.work and frame.chunks[frame.work] == 3:
            raise ConnectionError("retry lost after first delete")

    def overlap(self, *args):
        # This save finished verification. A competing same-owner retry
        # discards its first batch and then disappears before clearing the key.
        with monkeypatch.context() as patch:
            _after_commits(patch, driver, store, interrupt)
            with pytest.raises(ConnectionError, match="retry lost"):
                store.checkpoint(life, "owner", _snapshot(3))
        original(self, *args)

    with monkeypatch.context() as patch:
        patch.setattr(experience_store._CheckpointRotation, "_publish", overlap)
        with pytest.raises(JournalConflictError):
            store.checkpoint(life, "owner", _snapshot(3))
    assert store.load(life, "owner").checkpoint == _snapshot(2)
    store.checkpoint(life, "owner", _snapshot(3))
    assert store.load(life, "owner").checkpoint == _snapshot(3)


@pytest.mark.parametrize("damage", ["replace", "missing", "extra", "misordered"])
def test_damaged_staging_never_becomes_active(rotation, monkeypatch, damage):
    driver, life, store = rotation
    before = _frame(driver, life)
    original = experience_store._CheckpointRotation._stage

    def damage_stage(self, generation, payload):
        original(self, generation, payload)
        query = {
            "replace": "SET c.data=$data",
            "misordered": "WITH c MATCH (d:SophiaMemoryChunk {life_id:$life,record_key:$key, "
            "kind:'payload',position:3}) WITH c,d,c.data AS first "
            "SET c.data=d.data,d.data=first",
            "missing": "DELETE c",
            "extra": "CREATE (:SophiaMemoryChunk {life_id:$life, record_key:$key, "
            "kind:'payload', position:100, data:$data})",
        }[damage]
        with driver.session(database="neo4j") as session:
            session.run(
                "MATCH (c:SophiaMemoryChunk {life_id:$life,record_key:$key,kind:'payload',position:0}) "
                + query,
                life=life,
                key="checkpoint:" + generation,
                data=bytearray(32),
            ).consume()

    with monkeypatch.context() as patch:
        patch.setattr(experience_store._CheckpointRotation, "_stage", damage_stage)
        with pytest.raises(CorruptExperienceStore):
            store.checkpoint(life, "owner", _snapshot(3))
    assert store.load(life, "owner").checkpoint == _snapshot(2)
    assert _frame(driver, life).previous == before.previous
    store.checkpoint(life, "owner", _snapshot(3))
    after = _frame(driver, life)
    assert after.chunks == {after.active: 5, before.active: 5}
