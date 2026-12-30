"""Journal visibility and crash recovery across real Neo4j commits."""

from uuid import uuid4

import pytest

from sophia.cognition import experience_store
from sophia.cognition.experience_store import (
    CorruptExperienceStore,
    JournalConflictError,
    JournalEntry,
    Neo4jExperienceStore,
    OwnershipError,
)

pytestmark = pytest.mark.integration
# Five chunks, including an incomplete final batch.
LARGE = bytes(range(129))


@pytest.fixture
def journal(isolated_life, monkeypatch):
    driver, life = isolated_life
    monkeypatch.setattr(experience_store, "_CHUNK_BYTES", 32)
    monkeypatch.setattr(experience_store, "_CHUNK_BATCH", 2)
    store = Neo4jExperienceStore(driver)
    store.claim(life, "owner")
    return driver, life, store


def _observe(monkeypatch, journal, kind, check):
    """Use a separate session to see only committed transactions."""
    driver, life, store = journal
    original = store._owned

    def owned(life_id, writer_id, operation):
        result = original(life_id, writer_id, operation)
        with driver.session(database="neo4j") as session:
            row = session.run(
                "MATCH (l:SophiaMemoryLife {life_id:$life}) "
                "OPTIONAL MATCH (j:SophiaExperienceJournal {life_id:$life,sequence:1}) "
                "OPTIONAL MATCH (c:SophiaMemoryChunk {life_id:$life, "
                "record_key:'journal:1',kind:$kind}) "
                "RETURN l.admitted_sequence AS admitted, l.completed_sequence AS completed, "
                "j.payload_digest IS NOT NULL AS payload, "
                "j.receipt_digest IS NOT NULL AS receipt, count(c) AS chunks",
                life=life,
                kind=kind,
            ).single(strict=True)
        assert row["payload"] == (row["admitted"] == 1)
        assert row["receipt"] == (row["completed"] == 1)
        check(row["chunks"], row[kind])
        return result

    monkeypatch.setattr(store, "_owned", owned)


def _write(store, life, kind, data=LARGE, owner="owner"):
    if kind == "payload":
        return store.append(life, owner, "event", data)
    return store.complete(life, owner, 1, data)


@pytest.mark.parametrize("kind", ["payload", "receipt"])
def test_journal_publishes_only_verified_payload_and_receipt_batches(
    journal, monkeypatch, kind
):
    driver, life, store = journal
    if kind == "receipt":
        store.append(life, "owner", "event", LARGE)
    observed = []

    def check(count, visible):
        observed.append((count, visible))
        assert not visible or count == 5

    with monkeypatch.context() as patch:
        _observe(patch, journal, kind, check)
        _write(store, life, kind)
    assert (2, False) in observed and (4, False) in observed
    assert observed[-1] == (5, True)
    assert all(0 <= b[0] - a[0] <= 2 for a, b in zip([(0, False)] + observed, observed))
    _write(store, life, kind)
    with pytest.raises(JournalConflictError):
        _write(store, life, kind, LARGE[::-1])
    store.release(life, "owner")
    reopened = Neo4jExperienceStore(driver)
    reopened.claim(life, "next")
    assert reopened.load(life, "next").entries == (
        JournalEntry(1, "event", LARGE, LARGE if kind == "receipt" else None),
    )


@pytest.mark.parametrize("kind", ["payload", "receipt"])
def test_interrupted_batches_stay_invisible_and_a_shorter_retry_can_finish(
    journal, monkeypatch, kind
):
    driver, life, store = journal
    if kind == "receipt":
        store.append(life, "owner", "event", b"first")

    def interrupt(count, visible):
        if count == 4 and not visible:
            raise RuntimeError("lost writer")

    with monkeypatch.context() as patch:
        _observe(patch, journal, kind, interrupt)
        with pytest.raises(RuntimeError, match="lost writer"):
            _write(store, life, kind)
    old = store.inspect_entry(life, "event")
    if kind == "payload":
        assert old is None
    else:
        assert old.payload == b"first" and old.receipt is None
    store.release(life, "owner")
    reopened = Neo4jExperienceStore(driver)
    reopened.claim(life, "next")
    before = reopened.load(life, "next")
    assert before.entries == (
        () if kind == "payload" else (JournalEntry(1, "event", b"first", None),)
    )
    counts = [4]
    with monkeypatch.context() as patch:
        _observe(patch, (driver, life, reopened), kind, lambda n, _: counts.append(n))
        _write(reopened, life, kind, b"new", owner="next")
    assert all(abs(b - a) <= 2 for a, b in zip(counts, counts[1:]))
    assert reopened.load(life, "next").entries == (
        (
            JournalEntry(1, "event", b"new", None)
            if kind == "payload"
            else JournalEntry(1, "event", b"first", b"new")
        ),
    )


@pytest.mark.parametrize("takeover", [False, True])
def test_stale_writer_cannot_publish_over_replacement(journal, monkeypatch, takeover):
    driver, life, store = journal
    successor = Neo4jExperienceStore(driver) if takeover else store
    replaced = False

    def replace(count, visible):
        nonlocal replaced
        if count == 4 and not visible and not replaced:
            replaced = True
            if takeover:
                store.release(life, "owner")
                successor.claim(life, "owner")
            successor.append(life, "owner", "other", b"replacement")

    with monkeypatch.context() as patch:
        _observe(patch, journal, "payload", replace)
        with pytest.raises(OwnershipError if takeover else JournalConflictError):
            store.append(life, "owner", "event", LARGE)
    assert successor.load(life, "owner").entries == (
        JournalEntry(1, "other", b"replacement", None),
    )


def test_reacquiring_same_writer_id_does_not_resume_old_attempt(journal, monkeypatch):
    _, life, store = journal

    def reclaim(count, visible):
        if count == 2 and not visible:
            # Leave the token and watermarks untouched. Only the claim changes.
            store.release(life, "owner")
            store.claim(life, "owner")

    with monkeypatch.context() as patch:
        _observe(patch, journal, "payload", reclaim)
        with pytest.raises(OwnershipError, match="claim changed"):
            store.append(life, "owner", "event", LARGE)
    assert store.inspect_entry(life, "event") is None
    store.append(life, "owner", "event", LARGE)
    assert store.load(life, "owner").entries == (JournalEntry(1, "event", LARGE, None),)


def test_receipt_cannot_replace_a_payload_reservation(journal):
    driver, life, store = journal
    original = store.append(life, "owner", "event", LARGE)
    with driver.session(database="neo4j") as session:
        session.run(
            "MATCH (l:SophiaMemoryLife {life_id:$life}) SET l.staging_journal=$token",
            life=life,
            token=f"1:payload:{uuid4().hex}",
        ).consume()
    with pytest.raises(CorruptExperienceStore, match="staging disagrees"):
        store.complete(life, "owner", 1, b"receipt")
    assert store.load(life, "owner").entries == (original,)


def test_rewound_watermark_cannot_discard_a_published_payload(journal):
    driver, life, store = journal
    original = store.append(life, "owner", "event", LARGE)
    with driver.session(database="neo4j") as session:
        session.run(
            "MATCH (l:SophiaMemoryLife {life_id:$life}) "
            "SET l.admitted_sequence=0, l.staging_journal=$token",
            life=life,
            token=f"1:payload:{uuid4().hex}",
        ).consume()
        with pytest.raises(CorruptExperienceStore, match="already published"):
            store.append(life, "owner", "other", b"replacement")
        # Repair only the injected metadata to verify the original chunks.
        session.run(
            "MATCH (l:SophiaMemoryLife {life_id:$life}) "
            "SET l.admitted_sequence=1 REMOVE l.staging_journal",
            life=life,
        ).consume()
    assert store.load(life, "owner").entries == (original,)


def test_corrupted_staging_cannot_publish(journal, monkeypatch):
    driver, life, store = journal

    def damage(count, visible):
        if count == 2 and not visible:
            with driver.session(database="neo4j") as session:
                session.run(
                    "MATCH (c:SophiaMemoryChunk {life_id:$life,record_key:'journal:1',"
                    "kind:'payload',position:0}) SET c.data=$bad",
                    life=life,
                    bad=bytearray(32),
                ).consume()

    with monkeypatch.context() as patch:
        _observe(patch, journal, "payload", damage)
        with pytest.raises(CorruptExperienceStore):
            store.append(life, "owner", "event", LARGE)
    assert store.inspect_entry(life, "event") is None
    store.append(life, "owner", "event", LARGE)
    assert store.load(life, "owner").entries == (JournalEntry(1, "event", LARGE, None),)
