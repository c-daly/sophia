"""Exercise decision retention with actual Cliste memory and a controlled projection."""

from datetime import datetime, timedelta, timezone

import pytest
from logos_events.language import (
    AbstainAct,
    DirectedClaim,
    EntityTerm,
    GraphEvidence,
    InformAct,
    LanguageDecision,
    OccurrenceEvidence,
    decision_key,
    first_decision_id,
    user_generation,
    user_observation_id,
)
from redis.exceptions import ConnectionError as RedisConnectionError

from sophia.cognition.continuing_memory import ContinuingMemory
from sophia.cognition.experience import Experience, ExperienceKind, canonical_json
from sophia.cognition.experience_store import (
    JournalConflictError,
    JournalReadPage,
    JournalReadRecord,
)
from sophia.cognition.language_decisions import (
    InvalidLanguageDecision,
    LanguageDecisionConflict,
    LanguageDecisionPublisher,
)
from test_continuing_memory import JournalDouble, coordinator

pytestmark = pytest.mark.unit

LIFE = "test-life"
CONVERSATION = "fictional-world"
REQUEST = "current-request"
OBSERVED_AT = datetime(2026, 12, 23, 12, 15, 32, 123456, tzinfo=timezone.utc)
DECIDED_AT = OBSERVED_AT + timedelta(seconds=1)
GENERATION = user_generation(CONVERSATION, REQUEST, OBSERVED_AT)
USER_EVENT = user_observation_id(CONVERSATION, REQUEST)
DECISION_ID = first_decision_id(LIFE, CONVERSATION, REQUEST, GENERATION)
KEY = decision_key(LIFE, CONVERSATION, REQUEST, GENERATION)


class InspectableJournal(JournalDouble):
    @staticmethod
    def _record(entry):
        return JournalReadRecord(
            entry.sequence, entry.event_id, {}, entry.receipt, entry.payload
        )

    def inspect_entry(self, life_id, event_id):
        assert life_id == LIFE
        for entry in self.entries:
            if entry.event_id == event_id:
                return self._record(entry)
        return None

    def inspect_page(self, life_id, *, after_sequence=0, high_watermark=None, limit=50):
        assert life_id == LIFE
        upper = len(self.entries) if high_watermark is None else high_watermark
        if not after_sequence <= upper <= len(self.entries):
            raise ValueError("invalid journal cursor")
        records = tuple(
            self._record(entry) for entry in self.entries[after_sequence:upper][:limit]
        )
        return JournalReadPage(records, upper, None)


class ProjectionDouble:
    def __init__(self, journal):
        self.journal = journal
        self.values = {}
        self.calls = 0
        self.fail = False

    def eval(self, script, number_of_keys, key, payload, ttl):
        self.calls += 1
        assert "'NX', 'EX'" in script and number_of_keys == 1
        assert ttl == 3600
        decision = LanguageDecision.model_validate_json(payload)
        entry = self.journal.inspect_entry(decision.life_id, decision.decision_id)
        assert entry is not None and entry.receipt is not None, "premature projection"
        if self.fail:
            raise RedisConnectionError("projection unavailable")
        if key in self.values:
            return 2 if self.values[key] == payload else 0
        self.values[key] = payload
        return 1


def observation(event_id, request_id, text, occurred_at):
    return Experience(
        life_id=LIFE,
        event_id=event_id,
        conversation_id=CONVERSATION,
        request_id=request_id,
        kind=ExperienceKind.OBSERVATION,
        source="hermes",
        role="user",
        occurred_at=occurred_at,
        content_json=canonical_json(
            {"payload": {"text": text, "request": {"prompt": text}}, "generation": None}
        ),
    )


def new_decision(support, basis):
    evidence = OccurrenceEvidence(
        ref="earlier-observation",
        life_id=LIFE,
        event_id=support.event_id,
        sequence=support.sequence,
        whole_digest=support.whole_digest,
        material_members_digest=support.material_members_digest,
    )
    return LanguageDecision(
        decision_id=DECISION_ID,
        life_id=LIFE,
        conversation_id=CONVERSATION,
        request_id=REQUEST,
        user_event_id=USER_EVENT,
        user_generation=GENERATION,
        based_on_sequence=basis.sequence,
        decided_at=DECIDED_AT,
        act=InformAct(
            claims=(
                DirectedClaim(
                    claim_id="claim",
                    subject=EntityTerm(ref="node-rivo", label="Rivo"),
                    predicate=EntityTerm(ref="relation-follows", label="follows"),
                    object=EntityTerm(ref="node-telic", label="Telic"),
                    support_refs=(evidence.ref,),
                ),
            ),
        ),
        evidence=(evidence,),
    )


@pytest.fixture
def setup():
    journal = InspectableJournal()
    memory = ContinuingMemory(journal, LIFE)
    service = coordinator(memory)
    try:
        support = service.admit(
            observation(
                "earlier",
                "earlier-request",
                "Rivo follows Telic.",
                OBSERVED_AT - timedelta(seconds=10),
            )
        )
        origin = service.admit(
            observation(USER_EVENT, REQUEST, "Whom does Rivo follow?", OBSERVED_AT)
        )
        cache = ProjectionDouble(journal)
        publisher = LanguageDecisionPublisher(service, journal, cache)
        yield journal, memory, service, cache, publisher, new_decision(support, origin)
    finally:
        memory.close()


def test_first_decision_is_durable_immutable_and_exactly_replayable(setup):
    journal, memory, service, cache, publisher, decision = setup
    result = publisher.publish(decision)
    assert result.status == "published"
    assert memory.sequence == 3
    assert result.receipt.sequence == 3
    decoded = service.readback(result.receipt).experience
    assert decoded.kind == ExperienceKind.INFERENCE
    assert decoded.role == "language_decision"
    assert decoded.related_event_ids == (USER_EVENT, "earlier")
    assert decoded.content["decision"] == decision.model_dump(mode="json")
    assert decoded.content["decision_digest"] == decision.digest()
    assert cache.values[KEY] == decision.canonical_json()

    retry = publisher.publish(decision)
    assert retry.status == "already_published" and retry.receipt == result.receipt
    assert len(journal.entries) == 3
    cache.values.clear()  # Projection expired while the life remained permanent.
    changed = decision.model_copy(
        update={"act": AbstainAct(reason="conflicting_evidence")}
    )
    with pytest.raises(LanguageDecisionConflict, match="identity"):
        publisher.publish(changed)
    assert cache.values == {}
    assert publisher.publish(decision).receipt == result.receipt
    assert cache.values[KEY] == decision.canonical_json()
    assert len(journal.entries) == 3


def test_projection_outage_does_not_lose_decision_and_restart_can_republish(setup):
    journal, memory, _, cache, publisher, decision = setup
    cache.fail = True
    result = publisher.publish(decision)
    assert result.status == "unavailable"
    assert len(journal.entries) == 3 and journal.entries[-1].receipt is not None
    assert cache.values == {}
    memory.close()
    restored = ContinuingMemory(journal, LIFE)
    try:
        cache.fail = False
        retry = LanguageDecisionPublisher(
            coordinator(restored), journal, cache
        ).publish(decision)
        assert retry.status == "published"
        assert retry.receipt == result.receipt
        assert restored.sequence == 3
        assert cache.values[KEY] == decision.canonical_json()
    finally:
        restored.close()


def test_uncertain_admission_never_publishes_before_durable_completion(setup):
    journal, _, _, cache, publisher, decision = setup
    journal.fail = "before_complete"
    with pytest.raises(ConnectionError, match="before_complete"):
        publisher.publish(decision)
    assert cache.calls == 0 and journal.entries[-1].receipt is None
    result = publisher.publish(decision)
    assert result.status == "published"
    assert result.receipt.sequence == 3
    assert len(journal.entries) == 3 and journal.entries[-1].receipt is not None


def test_wrong_generation_digest_or_future_basis_rejected_before_admission(setup):
    journal, _, _, cache, publisher, decision = setup
    wrong_generation = user_generation(
        CONVERSATION, REQUEST, OBSERVED_AT + timedelta(microseconds=1)
    )
    incorrect = decision.model_copy(
        update={
            "user_generation": wrong_generation,
            "decision_id": first_decision_id(
                LIFE, CONVERSATION, REQUEST, wrong_generation
            ),
        }
    )
    with pytest.raises(InvalidLanguageDecision, match="observed user turn"):
        publisher.publish(incorrect)
    evidence = decision.evidence[0].model_copy(update={"whole_digest": "a" * 64})
    with pytest.raises(InvalidLanguageDecision, match="support disagrees"):
        publisher.publish(decision.model_copy(update={"evidence": (evidence,)}))
    with pytest.raises(InvalidLanguageDecision, match="basis sequence"):
        publisher.publish(decision.model_copy(update={"based_on_sequence": 100}))
    assert len(journal.entries) == 2 and cache.calls == 0


def test_graph_support_requires_verification_and_source_origin(setup):
    journal, _, service, cache, publisher, decision = setup
    graph = GraphEvidence(
        ref=decision.evidence[0].ref,
        record_id="directed-edge",
        record_kind="edge",
        snapshot_digest="b" * 64,
        source_event_id="earlier",
    )
    chosen = decision.model_copy(update={"evidence": (graph,)})
    with pytest.raises(InvalidLanguageDecision, match="snapshot is unverified"):
        publisher.publish(chosen)
    verified = LanguageDecisionPublisher(
        service, journal, cache, graph_verifier=lambda item: item == graph
    )
    missing = graph.model_copy(update={"source_event_id": "missing"})
    with pytest.raises(InvalidLanguageDecision, match="absent from basis"):
        verified.publish(chosen.model_copy(update={"evidence": (missing,)}))
    assert len(journal.entries) == 2 and cache.calls == 0
    receipt = verified.publish(chosen).receipt
    assert service.readback(receipt).experience.related_event_ids == (
        USER_EVENT,
        "earlier",
    )


def test_future_dated_support_is_rejected_even_if_already_committed(setup):
    journal, _, service, cache, publisher, decision = setup
    future = service.admit(
        observation(
            "future-evidence",
            "future-request",
            "Rivo follows another entity.",
            DECIDED_AT + timedelta(seconds=1),
        )
    )
    evidence = decision.evidence[0].model_copy(
        update={
            "event_id": future.event_id,
            "sequence": future.sequence,
            "whole_digest": future.whole_digest,
            "material_members_digest": future.material_members_digest,
        }
    )
    with pytest.raises(InvalidLanguageDecision, match="postdates decision"):
        publisher.publish(
            decision.model_copy(
                update={"evidence": (evidence,), "based_on_sequence": future.sequence}
            )
        )
    assert len(journal.entries) == 3 and cache.calls == 0


def test_concurrent_decision_admission_conflict_is_reported_consistently(
    setup, monkeypatch
):
    journal, _, service, cache, publisher, decision = setup

    def conflicting_admission(*args, **kwargs):
        raise JournalConflictError("conflicting payload")

    monkeypatch.setattr(service, "admit", conflicting_admission)
    with pytest.raises(LanguageDecisionConflict, match="conflicting decision identity"):
        publisher.publish(decision)
    assert len(journal.entries) == 2 and cache.calls == 0


def test_revision_is_a_separate_retained_event_without_overwriting_projection(setup):
    journal, _, service, cache, publisher, decision = setup
    first = publisher.publish(decision)
    revision = decision.model_copy(
        update={
            "decision_id": "revision-id",
            "supersedes": DECISION_ID,
            "based_on_sequence": first.receipt.sequence,
            "decided_at": DECIDED_AT + timedelta(seconds=1),
            "act": AbstainAct(reason="insufficient_evidence"),
            "evidence": (),
        }
    )
    result = publisher.publish(revision)
    assert result.status == "retained_revision" and result.receipt.sequence == 4
    assert service.readback(result.receipt).experience.related_event_ids == (
        USER_EVENT,
        DECISION_ID,
    )
    assert cache.values[KEY] == decision.canonical_json()
    assert cache.calls == 1
    cache.values.clear()
    assert publisher.publish(revision).receipt == result.receipt
    assert cache.values == {} and cache.calls == 1
    assert len(journal.entries) == 4


def test_conflicting_projection_never_overwrites_existing_content(setup):
    journal, _, _, cache, publisher, decision = setup
    cache.values[KEY] = "other content"
    with pytest.raises(LanguageDecisionConflict, match="projection conflicts"):
        publisher.publish(decision)
    assert len(journal.entries) == 3 and journal.entries[-1].receipt is not None
    assert cache.values[KEY] == "other content"
