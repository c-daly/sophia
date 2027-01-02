"""Exercise the actual Cliste representation and owner across failure boundaries."""

import asyncio
from dataclasses import replace
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from threading import Event, current_thread

import pytest
import torch
from cliste.codecs.text import read_utf8, utf8_vectors

from sophia.cognition import experience_store
from sophia.cognition.body_experience import BodyEffectLoop, action_cue
from sophia.cognition.continuing_memory import ContinuingMemory
from sophia.cognition.experience import (
    CONTENT_V2,
    LEGACY_CODEC_VERSION,
    AdmissionReceipt,
    EncodedExperience,
    Experience,
    ExperienceDecoder,
    ExperienceEncoder,
    ExperienceKind,
    canonical_json,
    vector_bytes,
    vector_rows,
)
from sophia.cognition.experience_service import ExperienceCoordinator, ExperienceService
from sophia.cognition.experience_store import (
    Checkpoint,
    JournalConflictError,
    JournalEntry,
    OwnershipError,
    StoreState,
)
from sophia.operational_inspection import OperationalInspectionRecorder

pytestmark = pytest.mark.unit


class JournalDouble:
    """A small persistence test double with explicit uncertain-commit failures."""

    def __init__(self, life_id="test-life"):
        self.life_id = life_id
        self.lease_seconds = 120
        self.writer = None
        self.entries: list[JournalEntry] = []
        self.snapshot: Checkpoint | None = None
        self.fail = None

    def claim(self, life_id, writer_id):
        assert life_id == self.life_id
        assert self.writer is None
        self.writer = writer_id

    def renew(self, life_id, writer_id):
        assert life_id == self.life_id and self.writer == writer_id

    def run_owned(self, life_id, writer_id, operation):
        self.renew(life_id, writer_id)
        return operation(self)

    def release(self, life_id, writer_id):
        self.renew(life_id, writer_id)
        self.writer = None

    def load(self, life_id, writer_id, *, previous=False, genesis=False):
        self.renew(life_id, writer_id)
        snapshot = None if previous or genesis else self.snapshot
        sequence = snapshot.sequence if snapshot else 0
        receipts = tuple(
            (record.sequence, record.event_id, record.receipt)
            for record in self.entries[:sequence]
        )
        return StoreState(
            snapshot,
            tuple(self.entries[sequence:]),
            receipts,
            recovered=previous or genesis,
        )

    def append(self, life_id, writer_id, event_id, payload, metadata=None):
        self.renew(life_id, writer_id)
        for entry in self.entries:
            if entry.event_id == event_id:
                if entry.payload != payload:
                    raise ValueError("conflicting event")
                return entry
        entry = JournalEntry(len(self.entries) + 1, event_id, payload, None)
        self.entries.append(entry)
        self._interrupt("after_append")
        return entry

    def complete(self, life_id, writer_id, sequence, receipt):
        self.renew(life_id, writer_id)
        self._interrupt("before_complete")
        self.entries[sequence - 1] = replace(
            self.entries[sequence - 1], receipt=receipt
        )
        self._interrupt("after_complete")

    def checkpoint(self, life_id, writer_id, checkpoint):
        self.renew(life_id, writer_id)
        self._interrupt("before_checkpoint")
        self.snapshot = checkpoint
        self._interrupt("after_checkpoint")

    def _interrupt(self, stage):
        if self.fail == stage:
            self.fail = None
            raise ConnectionError(stage)


def experience(event_id: str, text: str = "  Owl 🦉\n café\t ") -> Experience:
    return Experience(
        life_id="test-life",
        event_id=event_id,
        conversation_id="conversation",
        request_id="request",
        kind=ExperienceKind.OUTPUT,
        source="hermes",
        role="assistant",
        occurred_at=datetime(2026, 12, 22, tzinfo=timezone.utc),
        content_json=canonical_json(
            {"text": text, "annotation": {"relations": [["owl", "heard", "river"]]}}
        ),
    )


def coordinator(memory):
    return ExperienceCoordinator(memory, ExperienceEncoder(), ExperienceDecoder())


def test_inspection_readback_uses_exact_occurrence_without_admitting_or_recalling(
    monkeypatch,
):
    journal = JournalDouble()
    memory = ContinuingMemory(journal, "test-life")
    service = coordinator(memory)
    try:
        first = service.admit(experience("first", "same"))
        second = service.admit(experience("second", "same"))
        assert memory.sequence == 2
        assert len(journal.entries) == 2

        def forbidden_renew(*args):
            pytest.fail("readback attempted to renew the writer lease")

        with monkeypatch.context() as context:
            context.setattr(journal, "renew", forbidden_renew)
            assert service.readback(first).experience.event_id == "first"
            assert service.readback(second).experience.event_id == "second"
            with pytest.raises(ValueError, match="absent"):
                service.readback(first.model_copy(update={"event_id": "wrong"}))
            memory._dirty = True
            try:
                with pytest.raises(OwnershipError, match="unavailable"):
                    service.readback(first)
            finally:
                memory._dirty = False
        assert len(journal.entries) == 2
    finally:
        memory.close()


class BodyDouble:
    """Body feedback fixture with observable command dispatch and failure."""

    def __init__(self, journal):
        self.journal = journal
        self.commands = []
        self.effect = 1.0
        self.closed = False
        self.settled = True
        self.close_raises = False

    def describe(self):
        return {
            "entity_id": "session",
            "clock": "realtime",
            "sensors": [{"name": "range_scan", "angles_rad": [0]}],
            "actuators": [{"name": "pulse"}],
        }

    def observe(self):
        return {"capture_time": 1.0, "observation": {"range_scan": [4.0]}}

    def execute(self, command):
        assert self.journal.entries[-1].receipt is not None
        self.commands.append(command)
        return {
            "before": self.observe(),
            "capture_time": 2.0,
            "observation": {"range_scan": [4.0 + self.effect]},
            "settled": self.settled,
        }

    def close(self):
        self.closed = True
        if self.close_raises:
            raise OSError("unacknowledged close")


def test_body_policy_uses_observed_consequences_and_rejects_uncertain_feedback():
    journal = JournalDouble()
    memory = ContinuingMemory(journal, "test-life")
    service = coordinator(memory)
    body = BodyDouble(journal)
    loop = BodyEffectLoop(service, body)
    command = {"pulse": [0.5]}
    unknown = {"pulse": [-0.5]}
    try:
        assert loop.choose([command, unknown], 1) is None
        first = loop.execute(command, decision={"exploration": True})
        assert loop.choose([command, unknown], 1)["events"] == [first["event_id"]]
        # A contradicting observation must change the subsequent prediction.
        body.effect = -3.0
        second = loop.execute(command, decision={"exploration": True})
        assert loop.predict(command)["effect"] == -1.0
        assert loop.choose([command, unknown], 1) is None
        assert loop.choose([command, unknown], -1)["command"] == command
        # A large apparent effect without confirmed settling is uncertain.
        body.effect = 100.0
        body.settled = False
        body.close_raises = True
        uncertain = loop.execute(command, decision={"exploration": True})
        assert uncertain["status"] == "uncertain"
        assert uncertain["close_error"] == "unacknowledged close"
        assert body.closed
        prediction = loop.predict(command)
        assert prediction["effect"] == -1.0
        assert set(prediction["events"]) == {first["event_id"], second["event_id"]}
        recalled = service.recall(action_cue(loop.interface, command))
        assert {item.experience.event_id for item in recalled} == {
            first["event_id"],
            second["event_id"],
            uncertain["event_id"],
        }
        with pytest.raises(RuntimeError, match="operator recovery"):
            loop.execute(command, decision={"exploration": True})
        assert len(body.commands) == 3
    finally:
        memory.close()


class SetpointBody(BodyDouble):
    """Continuous feedback with a deliberately unrelated range change."""

    def describe(self):
        manifest = super().describe()
        manifest["sensors"].append({"name": "position", "shape": [2]})
        manifest["sensors"].append({"name": "velocity", "shape": [1]})
        manifest["actuators"] = [
            {"name": "first", "control": "setpoint", "feedback": "position"},
            {"name": "second", "control": "setpoint", "feedback": "velocity"},
        ]
        return manifest

    def execute(self, command):
        reply = super().execute(command)
        reply["command_elapsed"] = 0.2
        reply["before"]["observation"]["velocity"] = [0.5]
        reply["observation"]["velocity"] = [0.3]
        reply["before"]["observation"]["position"] = [0.1, -0.2]
        reply["observation"]["position"] = [0.2, -0.4]
        return reply


def test_setpoint_feedback_retains_motion_without_learning_a_settled_range_effect():
    journal = JournalDouble()
    memory = ContinuingMemory(journal, "test-life")
    body = SetpointBody(journal)
    body.settled = False
    loop = BodyEffectLoop(coordinator(memory), body)
    try:
        command = {"first": [0.3], "second": [-0.4]}
        moving = loop.execute(command, decision={})
        assert moving["status"] == "observed" and moving["effect"] is None
        body.settled = True
        partial = loop.execute({"second": [0.0]}, decision={})
        assert partial["status"] == "observed" and partial["effect"] is None
        assert loop.active and not body.closed
        assert body.commands == [command, {"second": [0.0]}]
        assert loop.predict(command) == {"events": [], "effect": None}
        assert loop.choose([{"second": [0.0]}], 1) is None
    finally:
        memory.close()

    recovered = ContinuingMemory(journal, "test-life")
    try:
        service = coordinator(recovered)
        hits = service.recall(action_cue(loop.interface, command))
        event = next(
            x.experience for x in hits if x.experience.event_id == moving["event_id"]
        )
        assert event.kind == ExperienceKind.OBSERVATION
        assert event.related_event_ids == (journal.entries[0].event_id,)
        assert event.content["feedback"]["observation"]["position"] == [0.2, -0.4]
        assert event.content["feedback"]["settled"] is False
        assert len(body.commands) == 2
    finally:
        recovered.close()


@pytest.mark.parametrize(
    "fault", ["missing", "other_axis", "shape", "bool", "stale", "timing", "settled"]
)
def test_setpoint_missing_or_invalid_measurement_interrupts_the_session(fault):
    journal = JournalDouble()
    memory = ContinuingMemory(journal, "test-life")
    body = SetpointBody(journal)
    dispatch = body.execute

    def damaged(command):
        reply = dispatch(command)
        if fault == "missing":
            del reply["observation"]["position"]
        elif fault == "other_axis":
            del reply["observation"]["velocity"]
        elif fault == "timing":
            reply["command_elapsed"] = -0.2
        elif fault == "settled":
            del reply["settled"]
        elif fault == "shape":
            reply["before"]["observation"]["position"] = [0.1]
        elif fault == "bool":
            reply["observation"]["position"][0] = True
        else:
            reply["capture_time"] = reply["before"]["capture_time"]
        return reply

    body.execute = damaged
    loop = BodyEffectLoop(coordinator(memory), body)
    try:
        event = loop.execute({"first": [0.5]}, decision={})
        assert event["status"] == "uncertain" and event["effect"] is None
        assert body.closed and not loop.active
    finally:
        memory.close()


def test_setpoint_admission_failure_releases_previous_movement():
    journal = JournalDouble()
    memory = ContinuingMemory(journal, "test-life")
    body = SetpointBody(journal)
    loop = BodyEffectLoop(coordinator(memory), body)
    try:
        loop.execute({"first": [0.1]}, decision={})
        journal.fail = "after_append"
        with pytest.raises(ConnectionError):
            loop.execute({"second": [-0.1]}, decision={})
        assert body.closed and not loop.active
        assert body.commands == [{"first": [0.1]}]
    finally:
        memory.close()


def test_old_action_outcomes_remain_available_after_upgrade():
    import hashlib
    import math

    from sophia.cognition.experience import WIDTH

    store = JournalDouble()
    body = BodyDouble(store)
    command = {"pulse": [0.5]}
    interface = {k: body.describe()[k] for k in ("sensors", "actuators", "clock")}
    # Frozen pre-upgrade encoding, independent of the active writer.
    digest = hashlib.sha256(
        canonical_json({"interface": interface, "command": command}).encode()
    ).digest()
    rng = torch.Generator(device="cpu").manual_seed(int.from_bytes(digest[:8], "big"))
    phase = torch.rand(WIDTH, generator=rng) * math.tau
    old_cue = torch.polar(torch.ones_like(phase), phase).unsqueeze(0)
    event = experience("old").model_copy(
        update={
            "role": "body_action_result",
            "kind": ExperienceKind.OBSERVATION,
            "source": "body",
            "content_json": canonical_json(
                {"command": command, "status": "observed", "effect": 3.0}
            ),
        }
    )
    retained = EncodedExperience(
        event,
        vector_bytes(utf8_vectors(event.wire_text())),
        vector_bytes(old_cue),
        LEGACY_CODEC_VERSION,
    )
    store.entries.append(JournalEntry(1, event.event_id, retained.to_bytes(), None))
    memory = ContinuingMemory(store, "test-life")
    try:
        loop = BodyEffectLoop(coordinator(memory), body)
        assert loop.choose([command], 1) == {
            "command": command,
            "effect": 3.0,
            "events": ["old"],
        }
        assert loop.choose([{"pulse": [-0.5]}], 1) is None
        new = loop.execute(command, decision={})
        prediction = loop.predict(command)
        assert prediction["effect"] == 2.0
        assert sorted(prediction["events"]) == sorted(["old", new["event_id"]])
        assert store.entries[0].payload == retained.to_bytes()
    finally:
        memory.close()


def test_body_command_is_not_dispatched_when_intent_admission_fails():
    journal = JournalDouble()
    memory = ContinuingMemory(journal, "test-life")
    body = BodyDouble(journal)
    loop = BodyEffectLoop(coordinator(memory), body)
    try:
        journal.fail = "after_append"
        with pytest.raises(ConnectionError):
            loop.execute({"pulse": [0.5]}, decision={"exploration": True})
        assert body.commands == []
    finally:
        memory.close()


def test_checkpoint_file_is_private_and_consumed_before_cleanup(monkeypatch):
    class FileStore(JournalDouble):
        def checkpoint_file(self, life_id, writer_id, sequence, path):
            self.path = path
            with path.open("rb") as stream:
                self.checkpoint(life_id, writer_id, Checkpoint(sequence, stream.read()))

    def reject_copy(path):
        pytest.fail(f"unexpected full checkpoint copy from {path}")

    store = FileStore()
    memory = ContinuingMemory(store, "test-life", checkpoint_interval=1)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_bytes", reject_copy)
        receipt = coordinator(memory).admit(experience("1"), utf8_vectors("owl"))
    assert store.snapshot.sequence == 1
    assert not store.path.exists()
    memory.close()
    restored = ContinuingMemory(store, "test-life")
    assert restored.readback(receipt).receipt == receipt
    restored.close()


def test_file_batches_are_bounded_and_retried_without_advancing(monkeypatch):
    monkeypatch.setattr(experience_store, "_CHUNK_BYTES", 3)
    monkeypatch.setattr(experience_store, "_CHUNK_BATCH", 2)
    writes = []

    class LimitedStream(BytesIO):
        def read(self, size=-1):
            assert size == 6
            return super().read(size)

    def write(tx, life, key, kind, payload, *, first_position):
        writes.append((first_position, payload))

    def retry(operation):
        operation(None)
        operation(None)

    monkeypatch.setattr(experience_store, "write_chunks", write)
    experience_store._write_batches(
        retry, "life", "key", "payload", LimitedStream(b"abcdefghijklmn")
    )
    assert writes == [(0, b"abcdef")] * 2 + [(2, b"ghijkl")] * 2 + [(4, b"mn")] * 2


def test_exact_readback_retry_and_distinct_occurrences_after_checkpoint():
    store = JournalDouble()
    memory = ContinuingMemory(store, "test-life", checkpoint_interval=2)
    service = coordinator(memory)
    cue = utf8_vectors("owl")
    first = service.admit(experience("1"), cue)
    assert service.admit(experience("1"), cue) == first
    second = service.admit(experience("2"), cue)
    assert first.whole_digest != second.whole_digest
    assert first.material_digest != second.material_digest
    assert first.time_digest != second.time_digest
    assert memory.sequence == 2
    assert store.snapshot and store.snapshot.sequence == 2
    assert service.recall(utf8_vectors("absent")) == ()
    before = service.recall(cue)
    assert {v.receipt for v in before} == {first, second}
    assert {v.experience.event_id: v.experience for v in before} == {
        "1": experience("1"),
        "2": experience("2"),
    }
    before[0].cues.zero_()
    assert all(torch.equal(v.cues, cue) for v in service.recall(cue))

    memory.close()
    restored = ContinuingMemory(store, "test-life", checkpoint_interval=2)
    service = coordinator(restored)
    assert service.admit(experience("1"), cue) == first
    assert {v.receipt for v in service.recall(cue)} == {first, second}
    with pytest.raises(ValueError, match="conflicting event"):
        service.admit(experience("1", "changed"), cue)
    third = service.admit(experience("3"), utf8_vectors("river"))
    assert third.sequence == 3
    assert third.time_digest not in {first.time_digest, second.time_digest}
    restored.close()


@pytest.mark.parametrize(
    "stage",
    [
        "after_append",
        "before_complete",
        "after_complete",
        "before_checkpoint",
        "after_checkpoint",
    ],
)
def test_uncertain_admission_replays_to_exactly_one_occurrence(stage):
    store = JournalDouble()
    memory = ContinuingMemory(store, "test-life", checkpoint_interval=1)
    service = coordinator(memory)
    input_event = experience("interrupted")
    cue = utf8_vectors("owl")
    store.fail = stage
    with pytest.raises(ConnectionError, match=stage):
        service.admit(input_event, cue)
    if stage in {"after_append", "before_complete", "after_complete"}:
        assert not service.available
    receipt = service.admit(input_event, cue)
    assert service.available
    assert receipt.sequence == memory.sequence == len(store.entries) == 1
    assert len(service.recall(cue)) == 1
    assert service.recall(cue)[0].experience == input_event
    assert service.recall(cue)[0].receipt == receipt
    memory.close()
    restarted = ContinuingMemory(store, "test-life")
    assert coordinator(restarted).admit(input_event, cue) == receipt
    assert restarted.sequence == 1
    restarted.close()


def test_process_restart_with_pending_journal_preserves_exact_clock_and_receipt():
    store = JournalDouble()
    memory = ContinuingMemory(store, "test-life", checkpoint_interval=8)
    service = coordinator(memory)
    cue = utf8_vectors("owl")
    first = service.admit(experience("1"), cue)
    store.fail = "before_complete"
    with pytest.raises(ConnectionError):
        service.admit(experience("2"), cue)
    # Model process death and lease expiry without graceful checkpoint publication.
    memory._stop_heartbeat()
    store.writer = None
    restarted = ContinuingMemory(store, "test-life")
    result = coordinator(restarted).recall(cue)
    assert len(result) == 2
    assert {r.receipt.sequence for r in result} == {1, 2}
    assert {r.experience.event_id for r in result} == {"1", "2"}
    assert next(r.receipt for r in result if r.experience.event_id == "1") == first
    assert store.entries[1].receipt is not None
    restarted.close()


def identified_event(token: str) -> Experience:
    return experience(token).model_copy(
        update={
            "conversation_id": f"conversation-{token}",
            "request_id": f"request-{token}",
            "related_event_ids": (f"prior-{token}",),
            "content_json": canonical_json(
                {
                    "generation": token,
                    "payload": {
                        "text": "Please say ID 123.",
                        "bindings": [
                            {
                                "node_uuid": token,
                                "name": "owl",
                                "properties": {"binding_id": token},
                            }
                        ],
                        "decision": {
                            "support_refs": [token],
                            "claim_id": token,
                            "attribution": f"the retained HCG edge record {token}",
                            "user_generation": token,
                            "subject": {"ref": token, "label": "river"},
                        },
                        "records": [
                            {
                                "origins": [token],
                                "relation": "near",
                                "source": token,
                                "target": token,
                            }
                        ],
                        "evidence": [{"text": "a fact", "event_id": token}],
                        "embedding_reference": {"sha256": token},
                        "events": [token],
                        "evidence_digest": token,
                        "stored_edge_ids": [token],
                    },
                }
            ),
        }
    )


@pytest.mark.parametrize(
    ("properties", "digest"),
    [
        # Frozen material and full journal SHA-256 from the original v2
        # writers (40c373d and 887c821). Regenerate only the generic UTF-8
        # vectors to avoid checking in 175 KB of dense test data.
        (
            '{"experience_generation":"old-token"}',
            "7d683ea59ca9de83c0084419c4b57946f9261e0e5f3a6bc7c8e85b58bade283e",
        ),
        ("{}", "79633e694d8216c4b2c9b8aa387cd2b09c23ef054d9ff2f35563e291c00e7bf8"),
    ],
)
def test_both_v2_splits_survive_journal_and_checkpoint_replay(properties, digest):
    import hashlib

    store = JournalDouble()
    event = experience("prior-graph").model_copy(
        update={
            "role": "graph_bound_annotation",
            "content_json": canonical_json(
                {"relations": [{"properties": {"experience_generation": "old-token"}}]}
            ),
        }
    )
    material = (
        '{"content":{"relations":[{"properties":'
        + properties
        + '}]},"kind":"output","role":"graph_bound_annotation"}'
    )
    old = EncodedExperience(
        event, vector_bytes(utf8_vectors(material)), b"", "cliste-utf8-content-v2"
    ).to_bytes()
    assert hashlib.sha256(old).hexdigest() == digest
    assert "old-token" not in event.split_material()[0]
    store.entries.append(JournalEntry(1, event.event_id, old, None))
    for expected_checkpoint in (False, True):
        assert (store.snapshot is not None) == expected_checkpoint
        memory = ContinuingMemory(store, "test-life")
        try:
            service = coordinator(memory)
            receipt = service.admit(event)
            assert receipt.codec_version == CONTENT_V2
            assert receipt.provenance is not None
            assert ("old-token" in receipt.provenance) == (properties == "{}")
            assert service.readback(receipt).experience == event
            assert memory.sequence == 1
            assert store.entries[0].payload == old
            with pytest.raises(JournalConflictError):
                service.admit(event.model_copy(update={"content_json": "{}"}))
        finally:
            memory.close()


def test_claim_delivery_generation_is_provenance_only():
    from sophia.ingestion.conversation_delivery import _generation
    from sophia.ingestion.proposal_processor import _claim_provenance

    def statement(token: str) -> Experience:
        event = experience("graph")
        delivery = {
            "role": "user",
            "conversation_id": token,
            "request_id": token,
            "generation": _generation(token, token, event.occurred_at, 1),
        }
        _, props = _claim_provenance({"metadata": {"experience_delivery": delivery}})
        assert props["experience_generation"] == delivery["generation"]
        return event.model_copy(
            update={
                "content_json": canonical_json(
                    {
                        "payload": {
                            "relations": [{"relation": "near", "properties": props}]
                        }
                    }
                )
            }
        )

    a, b = statement("one"), statement("two")
    first, second = ExperienceEncoder().encode(a), ExperienceEncoder().encode(b)
    assert first.material == second.material
    assert a.content != b.content
    for event in (a, b):
        assert Experience.from_material(*event.split_material()) == event


def test_identifiers_affect_bookkeeping_only_even_in_nested_graph_material():
    first, second = identified_event("unique-one"), identified_event("unique-two")
    encoder = ExperienceEncoder()
    a, b = encoder.encode(first), encoder.encode(second)
    assert a.material == b.material
    assert (
        a.material
        == encoder.encode(first.model_copy(update={"life_id": "other"})).material
    )
    assert a.to_bytes() != b.to_bytes()
    text = read_utf8(vector_rows(a.material))
    assert "unique-one" not in text
    assert "Please say ID 123." in text and "river" in text and "owl" in text
    assert "a fact" in text and "near" in text
    assert (
        encoder.encode(experience("1")).material
        != encoder.encode(experience("1", "different")).material
    )
    assert EncodedExperience.from_bytes(a.to_bytes()).experience == first
    assert Experience.from_material(text, first.split_material()[1]) == first


def test_identical_content_keeps_distinct_occurrences_across_restart_and_recall():
    store = JournalDouble()
    cue = utf8_vectors("owl")
    events = [identified_event("first"), identified_event("second")]
    memory = ContinuingMemory(store, "test-life", checkpoint_interval=2)
    try:
        receipts = [coordinator(memory).admit(event, cue) for event in events]
        assert (
            receipts[0].material_members_digest == receipts[1].material_members_digest
        )
        assert receipts[0].whole_digest != receipts[1].whole_digest
        assert "provenance" not in receipts[0].model_dump()
    finally:
        memory.close()
    restored = ContinuingMemory(store, "test-life")
    try:
        service = coordinator(restored)
        assert [service.readback(r).experience for r in receipts] == events
        assert {item.experience for item in service.recall(cue)} == set(events)
    finally:
        restored.close()


def test_legacy_journal_replays_without_enabling_legacy_writes():
    store = JournalDouble()
    event = experience("old").model_copy(update={"role": "graph_bound_annotation"})
    legacy = EncodedExperience(
        event,
        vector_bytes(utf8_vectors(event.wire_text())),
        vector_bytes(utf8_vectors("historic")),
        LEGACY_CODEC_VERSION,
    )
    store.entries.append(JournalEntry(1, event.event_id, legacy.to_bytes(), None))
    memory = ContinuingMemory(store, "test-life", checkpoint_interval=2)
    try:
        service = coordinator(memory)
        receipt = AdmissionReceipt.model_validate_json(store.entries[0].receipt)
        assert service.readback(receipt).experience == event
        assert service.admit(event) == receipt
        with pytest.raises(JournalConflictError):
            service.admit(event, utf8_vectors("different cue"))
        with pytest.raises(JournalConflictError):
            service.admit(
                event.model_copy(update={"content_json": canonical_json("changed")})
            )
        with pytest.raises(ValueError, match="legacy"):
            memory.admit(legacy)
        current = service.admit(experience("new"))
    finally:
        memory.close()
    reopened = ContinuingMemory(store, "test-life")
    try:
        assert coordinator(reopened).readback(current).experience == experience("new")
    finally:
        reopened.close()


def test_action_cue_uses_command_and_interface_content_across_sessions():
    first = action_cue(
        {"entity_id": "a", "clock": "realtime"}, {"pulse": [0.5], "command_id": "one"}
    )
    second = action_cue(
        {"entity_id": "b", "clock": "realtime"}, {"pulse": [0.5], "command_id": "two"}
    )
    assert torch.equal(first, second)
    assert not torch.equal(first, action_cue({"clock": "realtime"}, {"pulse": [-0.5]}))


def test_encoded_material_rejects_mismatched_payload_and_invalid_vectors():
    encoder = ExperienceEncoder()
    encoded = encoder.encode(experience("1"))
    with pytest.raises(ValueError, match="does not recover"):
        replace(encoded, experience=experience("2", "different content")).validate()
    with pytest.raises(ValueError, match="finite complex64"):
        encoder.encode(experience("1"), torch.ones(1, 2048))


def test_admission_skips_self_test_and_rechecks_each_journal_load(monkeypatch):
    reads = []

    def count_read(rows):
        reads.append(len(rows))
        return read_utf8(rows)

    monkeypatch.setattr("sophia.cognition.experience.read_utf8", count_read)
    journal = JournalDouble()
    memory = ContinuingMemory(journal, "test-life")
    try:
        event = experience("1", "first reading")
        receipt = coordinator(memory).admit(event)
        assert not reads
        payload = journal.entries[0].payload
        for expected in (1, 2):
            restored = EncodedExperience.from_bytes(payload)
            assert restored.verified_provenance() == receipt.provenance
            assert restored.to_bytes() == payload
            assert len(reads) == expected

        other, _ = experience("2", "different reading").split_material()
        changed = vector_bytes(utf8_vectors(other))
        with pytest.raises(ValueError, match="does not recover"):
            replace(restored, material=changed).validate()
    finally:
        memory.close()


def test_mutable_material_cannot_reuse_a_previous_decode():
    encoded = ExperienceEncoder().encode(experience("1", "first reading"))
    material = bytearray(encoded.material)
    record = replace(encoded, material=material)
    record.validate()
    other, _ = experience("2", "different reading").split_material()
    material[:] = vector_bytes(utf8_vectors(other))
    with pytest.raises(ValueError, match="does not recover"):
        record.validate()


@pytest.mark.asyncio
async def test_service_reuses_life_across_lifespans(monkeypatch):
    store = JournalDouble()
    monkeypatch.setattr(
        "sophia.cognition.experience_service.Neo4jExperienceStore",
        lambda driver, database: store,
    )
    service = await ExperienceService.start(None, "neo4j", "test-life")
    cue = utf8_vectors("owl")
    receipt = service.coordinator.admit(experience("turn"), cue)
    await service.close()
    assert store.writer is None
    assert store.snapshot and store.snapshot.sequence == 1
    with pytest.raises(RuntimeError, match="closed"):
        service.coordinator.recall(cue)
    restored = await ExperienceService.start(None, "neo4j", "test-life")
    try:
        assert restored.coordinator.recall(cue)[0].receipt == receipt
        assert restored.coordinator.admit(experience("next"), cue).sequence == 2
    finally:
        await restored.close()


def test_invalid_snapshot_recovers_from_verified_journal():
    store = JournalDouble()
    memory = ContinuingMemory(store, "test-life")
    cue = utf8_vectors("owl")
    first = coordinator(memory).admit(experience("first"), cue)
    memory.close()
    store.snapshot = Checkpoint(sequence=1, payload=b"not a Cliste snapshot")
    restored = ContinuingMemory(store, "test-life")
    assert coordinator(restored).recall(cue)[0].receipt == first
    assert coordinator(restored).admit(experience("next"), cue).sequence == 2
    restored.close()


def test_coordinator_authorizes_related_transaction_only_while_open():
    store = JournalDouble()
    memory = ContinuingMemory(store, "test-life")
    active = coordinator(memory)
    try:
        assert active.run_owned_transaction(lambda transaction: transaction) is store
    finally:
        memory.close()
    with pytest.raises(RuntimeError, match="closed"):
        active.run_owned_transaction(lambda transaction: transaction)


def test_inconsistent_receipt_prevents_restoring_a_corrupt_history():
    store = JournalDouble()
    memory = ContinuingMemory(store, "test-life")
    coordinator(memory).admit(experience("first"))
    memory.close()
    store.entries[0] = replace(store.entries[0], receipt=b"{}")
    with pytest.raises(ValueError):
        ContinuingMemory(store, "test-life")
    assert store.writer is None


@pytest.mark.parametrize("change", ["text", "cues"])
def test_same_seed_checkpoint_swap_does_not_change_durable_experience(change):
    original, swapped = JournalDouble(), JournalDouble()
    cue = utf8_vectors("owl")
    memory = ContinuingMemory(original, "test-life")
    receipt = coordinator(memory).admit(experience("event", "original text"), cue)
    memory.close()
    different = ContinuingMemory(swapped, "test-life")
    foreign_receipt = coordinator(different).admit(
        experience("event", "changed text" if change == "text" else "original text"),
        utf8_vectors("river") if change == "cues" else cue,
    )
    different.close()
    # The independent whole and time identities are generated with the same seed.
    # Their matching identity alone does not establish matching constituents.
    assert foreign_receipt.whole_digest == receipt.whole_digest
    assert foreign_receipt.time_digest == receipt.time_digest
    assert foreign_receipt != receipt
    original.snapshot = swapped.snapshot
    restored = ContinuingMemory(original, "test-life")
    result = coordinator(restored).recall(cue)
    assert len(result) == 1
    assert result[0].receipt == receipt
    assert result[0].experience == experience("event", "original text")
    assert torch.equal(result[0].cues, cue)
    restored.close()


@pytest.mark.asyncio
async def test_cancelled_close_still_waits_for_renewal_and_releases():
    entered, finish = Event(), Event()

    class BlockingJournal(JournalDouble):
        def renew(self, life_id, writer_id):
            super().renew(life_id, writer_id)
            if current_thread().name == "sophia-memory-lease":
                entered.set()
                assert finish.wait(timeout=5)

    store = BlockingJournal()
    store.lease_seconds = 1
    memory = ContinuingMemory(store, "test-life")
    service = ExperienceService(memory)
    assert await asyncio.to_thread(entered.wait, 5)
    closing = asyncio.create_task(service.close())
    await asyncio.sleep(0)
    closing.cancel()
    await asyncio.sleep(0)
    finish.set()
    with pytest.raises(asyncio.CancelledError):
        await closing
    await service.close()
    assert store.writer is None
    assert not memory.available


def test_writer_lease_renews_during_checkpoint_validation(monkeypatch):
    entered = Event()

    class ObservedJournal(JournalDouble):
        def renew(self, life_id, writer_id):
            super().renew(life_id, writer_id)
            if current_thread().name == "sophia-memory-lease":
                entered.set()

    store = ObservedJournal()
    store.lease_seconds = 1
    verify = ContinuingMemory._verified_base

    def slow_verify(memory, state):
        # Hold the restore thread until the independent heartbeat renews.
        assert entered.wait(timeout=5)
        return verify(memory, state)

    monkeypatch.setattr(ContinuingMemory, "_verified_base", slow_verify)
    memory = ContinuingMemory(store, "test-life")
    try:
        assert memory.available
        assert entered.is_set()
    finally:
        memory.close()


@pytest.mark.asyncio
async def test_service_waits_for_crashed_writer_lease(monkeypatch):
    class ExpiringJournal(JournalDouble):
        attempts = 0

        def claim(self, life_id, writer_id):
            self.attempts += 1
            if self.attempts == 1:
                raise OwnershipError("previous writer still holds lease")
            super().claim(life_id, writer_id)

        def release(self, life_id, writer_id):
            if self.writer == writer_id:
                super().release(life_id, writer_id)

    store = ExpiringJournal()
    monkeypatch.setattr(
        "sophia.cognition.experience_service.Neo4jExperienceStore",
        lambda driver, database: store,
    )
    service = await ExperienceService.start(None, "neo4j", "test-life")
    try:
        assert store.attempts == 2
        assert service.coordinator.admit(experience("turn")).sequence == 1
    finally:
        await service.close()


def test_checkpoint_inspection_reports_observed_write_and_restore():
    store = JournalDouble()
    recorder = OperationalInspectionRecorder("test-life")
    memory = ContinuingMemory(
        store, "test-life", checkpoint_interval=1, inspection=recorder
    )
    try:
        service = coordinator(memory)
        store.fail = "after_checkpoint"
        with pytest.raises(ConnectionError, match="after_checkpoint"):
            service.admit(experience("interrupted"))
        records = recorder.snapshot().records
        assert [r.outcome for r in records] == ["restored", "commit_uncertain"]
        assert records[-1].detail.kind == "checkpoint"
        assert records[-1].detail.sequence == 1
        assert records[-1].detail.size_bytes == len(store.snapshot.payload)
        assert records[-1].detail.duration_ms >= 0
    finally:
        memory.close()
    assert recorder.snapshot().records[-1].outcome == "committed"
    restored = ContinuingMemory(store, "test-life", inspection=recorder)
    try:
        record = recorder.snapshot().records[-1]
        assert record.outcome == "restored"
        assert record.record_id.startswith("operation-stage:")
        assert record.detail.kind == "checkpoint"
        assert record.detail.sequence == 1
        assert record.detail.replayed_count == 0
        assert record.detail.recovered is False
        assert record.correlation.event_id is None
    finally:
        restored.close()


def test_direct_cues_depend_only_on_current_utterance():
    encoder = ExperienceEncoder()

    def encode(token, text):
        item = experience(token).model_copy(
            update={
                "conversation_id": token,
                "request_id": token,
                "content_json": canonical_json(
                    {
                        "payload": {
                            "text": text,
                            "request": {"messages": [{"content": token}]},
                            "request_id": token,
                        }
                    }
                ),
            }
        )
        return encoder.encode(item)

    assert encode("one", "Nóinín 🦉").cues == encode("two", "Nóinín 🦉").cues
    assert encode("one", "Nóinín 🦉").cues != encode("one", "Orchid 🦉").cues
    assert encode("one", "").cues
    assert not encoder.encode(experience("bare")).cues


def test_turn_associations_survive_restart_and_exclude_self_and_later_turns():
    journal = JournalDouble()
    memory = ContinuingMemory(journal, "test-life", checkpoint_interval=2)

    def observe(key, text):
        return experience(key).model_copy(
            update={"content_json": canonical_json({"payload": {"text": text}})}
        )

    earlier = observe("earlier", "Lichen on bronze")
    reminder = observe("now", "Bronze leaf")
    try:
        service = coordinator(memory)
        first = service.admit(earlier)
        assert service.associate(first) == ()
        service.admit(observe("distractor", "Unrelated"))
        second = service.admit(reminder)
        assert service.associate(second) == (first,)
        later = service.admit(observe("later", "bronze"))
        assert set(r.sequence for r in service.associate(later)) == {1, 3}
        assert memory.sequence == 4
    finally:
        memory.close()
    restored = ContinuingMemory(journal, "test-life")
    try:
        service = coordinator(restored)
        assert service.admit(reminder) == second
        assert service.associate(second) == (first,)
        assert service.readback(first).experience == earlier
        assert service.associate(first) == ()
        assert restored.sequence == 4
    finally:
        restored.close()


def test_redelivery_joins_original_unbounded_turn_before_and_after_checkpoint():
    from sophia.cognition.experience_content import MAX_TEXT_CUES, text_cues
    from sophia.cognition.experience import WIDTH

    store = JournalDouble()
    text = " ".join(f"word{i}" for i in range(MAX_TEXT_CUES + 5))
    turn = experience("redelivered").model_copy(
        update={"content_json": canonical_json({"payload": {"text": text}})}
    )
    old = EncodedExperience(
        turn,
        vector_bytes(utf8_vectors(turn.split_material(CONTENT_V2)[0])),
        vector_bytes(text_cues(text, WIDTH, codec="text-regions-v1")),
        CONTENT_V2,
        text_cue_codec="text-regions-v1",
    )
    store.entries.append(JournalEntry(1, turn.event_id, old.to_bytes(), None))
    assert old.cues != ExperienceEncoder().encode(turn).cues
    for expected_checkpoint in (False, True):
        assert (store.snapshot is not None) == expected_checkpoint
        memory = ContinuingMemory(store, "test-life")
        try:
            service = coordinator(memory)
            original = service.admit(turn)
            assert original.codec_version == CONTENT_V2 and original.sequence == 1
            assert vector_bytes(service.readback(original).cues) == old.cues
            assert store.entries[0].payload == old.to_bytes()
            with pytest.raises(JournalConflictError):
                service.admit(turn, utf8_vectors("changed"))
            with pytest.raises(JournalConflictError):
                service.admit(turn.model_copy(update={"content_json": "{}"}))
            assert memory.sequence == 1
        finally:
            memory.close()


def test_local_cue_budget_preserves_the_full_utterance_and_replay():
    from sophia.cognition.experience_content import MAX_TEXT_CUES
    from sophia.cognition.experience import WIDTH

    text = " ".join(f"word{i}" for i in range(10_000)) + " 🦉 end"
    event = experience("long").model_copy(
        update={"content_json": canonical_json({"payload": {"text": text}})}
    )
    encoded = ExperienceEncoder().encode(event)
    assert len(vector_rows(encoded.cues)) == MAX_TEXT_CUES
    assert len(encoded.cues) == MAX_TEXT_CUES * WIDTH * 8
    material = read_utf8(vector_rows(encoded.material))
    assert (
        Experience.from_material(material, event.split_material()[1]).utterance()
        == text
    )
    assert EncodedExperience.from_bytes(encoded.to_bytes()) == encoded


def test_derived_text_cues_replay_exactly_and_reject_codec_drift():
    import json

    utterance = experience("spoken").model_copy(
        update={
            "content_json": canonical_json({"payload": {"text": "Café 東京 x x 🦉"}})
        }
    )
    encoder = ExperienceEncoder()
    episode = encoder.encode(utterance)
    assert EncodedExperience.from_bytes(episode.to_bytes()) == episode
    bare = encoder.encode(utterance, vector_rows(b"", allow_empty=True))
    assert len(episode.to_bytes()) - len(bare.to_bytes()) < 256
    explicit = encoder.encode(utterance, utf8_vectors("other"))
    old = replace(episode, text_cue_codec="text-regions-v1")
    assert EncodedExperience.from_bytes(old.to_bytes()) == old
    assert not explicit.derived_text_cues
    assert EncodedExperience.from_bytes(explicit.to_bytes()) == explicit
    data = json.loads(episode.to_bytes())
    data["cues"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="reconstructed"):
        EncodedExperience.from_bytes(canonical_json(data).encode("utf-8"))


def test_turn_derivation_retries_legacy_observation_without_changing_memory():
    store = JournalDouble()
    event = experience("early").model_copy(
        update={"content_json": canonical_json({"payload": {"text": "early turn"}})}
    )
    old = EncodedExperience(
        event,
        vector_bytes(utf8_vectors(event.wire_text())),
        b"",
        LEGACY_CODEC_VERSION,
    )
    store.entries.append(JournalEntry(1, event.event_id, old.to_bytes(), None))
    memory = ContinuingMemory(store, "test-life")
    try:
        service = coordinator(memory)
        prior = service.admit(event)
        assert prior.codec_version == LEGACY_CODEC_VERSION
        assert service.associate(prior) == ()
        assert memory.sequence == 1
        with pytest.raises(JournalConflictError):
            service.admit(event, utf8_vectors("new explicit cue"))
    finally:
        memory.close()


@pytest.mark.parametrize("stage", ["after_append", "after_complete"])
def test_goal_retry_keeps_the_original_future_across_recovery(stage):
    journal = JournalDouble()
    memory = ContinuingMemory(journal, "test-life")
    desired = experience("goal").model_copy(
        update={
            "kind": ExperienceKind.THOUGHT,
            "source": "sophia",
            "role": "desired_state",
        }
    )
    need = utf8_vectors("z")[0]
    journal.fail = stage
    with pytest.raises(ConnectionError, match=stage):
        memory.admit_goal(desired, need)
    original = memory.admit_goal(desired, need)
    assert original.sequence == len(journal.entries) == 1
    coordinator(memory).admit(experience("later"))
    assert memory.admit_goal(desired, need) == original
    memory.close()
    restored = ContinuingMemory(journal, "test-life")
    try:
        assert restored.admit_goal(desired, need) == original
        assert restored.sequence == 2
        with pytest.raises(JournalConflictError):
            restored.admit_goal(desired, -need)
        with pytest.raises(JournalConflictError):
            restored.admit_goal(desired.model_copy(update={"content_json": "{}"}), need)
    finally:
        restored.close()
