"""Real decision readback and Redis projection on explicitly disposable stores."""

from datetime import datetime, timedelta, timezone
import os
from uuid import uuid4

from logos_events.language import (
    AbstainAct,
    DirectedClaim,
    EntityTerm,
    InformAct,
    LanguageDecision,
    OccurrenceEvidence,
    decision_key,
    first_decision_id,
    user_generation,
    user_observation_id,
)
from neo4j import GraphDatabase
import pytest
from redis import Redis
from redis.backoff import NoBackoff
from redis.retry import Retry

from sophia.cognition.continuing_memory import ContinuingMemory
from sophia.cognition.experience import (
    Experience,
    ExperienceDecoder,
    ExperienceEncoder,
    ExperienceKind,
    canonical_json,
)
from sophia.cognition.experience_service import ExperienceCoordinator
from sophia.cognition.experience_store import Neo4jExperienceStore
from sophia.cognition.language_decisions import (
    LanguageDecisionConflict,
    LanguageDecisionPublisher,
)

pytestmark = pytest.mark.integration


@pytest.fixture
def disposable_stores():
    variables = (
        "SOPHIA_EXPERIENCE_TEST_URI",
        "SOPHIA_EXPERIENCE_TEST_USER",
        "SOPHIA_EXPERIENCE_TEST_PASSWORD",
        "SOPHIA_EXPERIENCE_TEST_MARKER",
        "SOPHIA_DELIVERY_TEST_REDIS_URI",
        "SOPHIA_DELIVERY_TEST_MARKER",
    )
    if not all(os.getenv(name) for name in variables):
        pytest.skip("explicitly marked disposable Neo4j and Redis required")
    uri, user, password, graph_marker, redis_uri, redis_marker = (
        os.environ[name] for name in variables
    )
    life_id = "sophia-language-decision-test-" + str(uuid4())
    with (
        GraphDatabase.driver(uri, auth=(user, password)) as driver,
        Redis.from_url(redis_uri, socket_timeout=12) as redis,
    ):
        with driver.session(database="neo4j") as session:
            confirmed = session.run(
                "MATCH (n:SophiaExperienceTestMarker {id:$marker}) RETURN count(n) AS count",
                marker=graph_marker,
            ).single(strict=True)
            assert confirmed["count"] == 1
        assert redis.get("logos:delivery-test-marker") == redis_marker.encode()
        try:
            yield driver, redis, redis_uri, life_id
        finally:
            with driver.session(database="neo4j") as session:
                session.run(
                    "MATCH (n {life_id:$life_id}) WHERE any(label IN labels(n) WHERE "
                    "label IN ['SophiaMemoryLife','SophiaExperienceJournal',"
                    "'SophiaMemoryCheckpoint','SophiaMemoryChunk']) DETACH DELETE n",
                    life_id=life_id,
                ).consume()


def test_real_decision_retention_timeout_restart_and_exact_retry(
    disposable_stores, monkeypatch
):
    driver, control, redis_uri, life_id = disposable_stores
    journal = Neo4jExperienceStore(driver)
    memory = ContinuingMemory(journal, life_id)
    service = ExperienceCoordinator(memory, ExperienceEncoder(), ExperienceDecoder())
    received_at = datetime.now(timezone.utc)
    conversation_id = f"conversation-{uuid4()}"
    request_id = "current-request"
    origin_id = user_observation_id(conversation_id, request_id)
    generation = user_generation(conversation_id, request_id, received_at)
    decision_id = first_decision_id(life_id, conversation_id, request_id, generation)
    key = decision_key(life_id, conversation_id, request_id, generation)

    def admit_observation(event_id, request, text, occurred_at):
        return service.admit(
            Experience(
                life_id=life_id,
                event_id=event_id,
                conversation_id=conversation_id,
                request_id=request,
                kind=ExperienceKind.OBSERVATION,
                source="hermes",
                role="user",
                occurred_at=occurred_at,
                content_json=canonical_json(
                    {
                        "payload": {"text": text, "request": {"prompt": text}},
                        "generation": None,
                    }
                ),
            )
        )

    try:
        support = admit_observation(
            "earlier-experience",
            "earlier-request",
            "Ael follows Kiri.",
            received_at - timedelta(seconds=30),
        )
        origin = admit_observation(
            origin_id, request_id, "Whom does Ael follow?", received_at
        )
        reference = OccurrenceEvidence(
            ref="earlier",
            life_id=life_id,
            event_id=support.event_id,
            sequence=support.sequence,
            whole_digest=support.whole_digest,
            material_members_digest=support.material_members_digest,
        )
        decision = LanguageDecision(
            decision_id=decision_id,
            life_id=life_id,
            conversation_id=conversation_id,
            request_id=request_id,
            user_event_id=origin_id,
            user_generation=generation,
            based_on_sequence=origin.sequence,
            decided_at=datetime.now(timezone.utc),
            act=InformAct(
                claims=(
                    DirectedClaim(
                        claim_id="follows",
                        subject=EntityTerm(ref="ael", label="Ael"),
                        predicate=EntityTerm(ref="follows", label="follows"),
                        object=EntityTerm(ref="kiri", label="Kiri"),
                        support_refs=(reference.ref,),
                    ),
                )
            ),
            evidence=(reference,),
        )
        original_admit = service.admit

        def admit_then_pause(experience, cues=None):
            # The real Redis server stops processing commands immediately
            # after the actual Neo4j/Cliste commit, so the short-lived client
            # encounters an uncertain publication response.
            receipt = original_admit(experience, cues)
            if experience.event_id == decision_id:
                assert control.client_pause(5000)
            return receipt

        monkeypatch.setattr(service, "admit", admit_then_pause)
        with Redis.from_url(
            redis_uri,
            socket_timeout=0.1,
            retry=Retry(NoBackoff(), 0),
        ) as short_client:
            result = LanguageDecisionPublisher(service, journal, short_client).publish(
                decision
            )
        assert result.status == "unavailable"
        committed = journal.inspect_entry(life_id, decision_id)
        assert committed is not None and committed.receipt == result.receipt.to_bytes()
        assert memory.sequence == 3
        retained = service.readback(result.receipt).experience
        assert retained.content["decision_digest"] == decision.digest()
        assert retained.related_event_ids == (origin_id, support.event_id)
        prior_projection = control.get(key)
        assert prior_projection in (None, decision.canonical_json().encode())
    finally:
        memory.close()

    restored = ContinuingMemory(Neo4jExperienceStore(driver), life_id)
    try:
        restored_service = ExperienceCoordinator(
            restored, ExperienceEncoder(), ExperienceDecoder()
        )
        restored_publisher = LanguageDecisionPublisher(
            restored_service, journal, control
        )
        retry = restored_publisher.publish(decision)
        assert retry.status == (
            "published" if prior_projection is None else "already_published"
        )
        assert retry.receipt == result.receipt
        assert restored.sequence == 3
        assert restored_service.readback(retry.receipt).experience == retained
        assert control.get(key) == decision.canonical_json().encode()
        assert control.expire(key, 15)
        assert restored_publisher.publish(decision).status == "already_published"
        assert 0 < control.ttl(key) <= 15
        control.delete(key)  # Model an expired projection while retaining the life.
        changed = decision.model_copy(
            update={"act": AbstainAct(reason="conflicting_evidence")}
        )
        with pytest.raises(LanguageDecisionConflict):
            restored_publisher.publish(changed)
        assert control.get(key) is None
        assert restored_publisher.publish(decision).receipt == result.receipt
        assert control.get(key) == decision.canonical_json().encode()
        assert restored.sequence == 3
    finally:
        restored.close()
        control.delete(key)
