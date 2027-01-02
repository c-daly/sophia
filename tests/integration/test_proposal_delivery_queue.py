"""Reliable delivery against an explicitly marked disposable Redis instance."""

import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
import hashlib
import json
import os
from urllib.parse import urlsplit
from uuid import uuid4

import pytest
import redis

from logos_config import RedisConfig
from logos_events.language import user_observation_id
from sophia.cognition.continuing_memory import ContinuingMemory
from sophia.cognition.experience_service import ExperienceService
from sophia.cognition.experience_store import Neo4jExperienceStore
from sophia.feedback.proposal_queue import (
    GraphProposalQueue,
    ProposalQueue,
    SpeechQueue,
)
from sophia.feedback.proposal_worker import ProposalWorker
from sophia.ingestion.conversation_delivery import ConversationDeliveryCoordinator

pytestmark = pytest.mark.integration


@pytest.fixture
def delivery_queue():
    uri = os.getenv("SOPHIA_DELIVERY_TEST_REDIS_URI")
    marker = os.getenv("SOPHIA_DELIVERY_TEST_MARKER")
    if not uri or not marker:
        pytest.skip("explicit disposable delivery Redis and marker required")
    parsed = urlsplit(uri)
    assert parsed.scheme == "redis" and parsed.hostname and parsed.port
    config = RedisConfig(
        host=parsed.hostname,
        port=parsed.port,
        db=int(parsed.path.lstrip("/") or "0"),
        password=parsed.password,
    )
    queue = ProposalQueue(config)
    client = queue.redis
    # Verify the sentinel before deleting or writing any fixed queue keys.
    assert client.get("logos:delivery-test-marker") == marker.encode()
    conversation = f"delivery-test-{uuid4()}"
    keys = (
        queue.QUEUE_KEY,
        queue.PROCESSING_KEY,
        GraphProposalQueue.QUEUE_KEY,
        GraphProposalQueue.PROCESSING_KEY,
        *(
            key
            for lane in range(SpeechQueue.PARTITIONS)
            for q in [SpeechQueue(queue, lane)]
            for key in (q.QUEUE_KEY, q.PROCESSING_KEY)
        ),
        queue.DEAD_LETTER_KEY,
        queue.CONTEXT_PREFIX + conversation,
        queue.GENERATION_PREFIX + conversation,
        queue.STAGES_PREFIX + conversation,
        queue.RECOLLECTION_PREFIX
        + json.dumps(["life", conversation], separators=(",", ":")),
    )
    client.delete(*keys)
    try:
        yield queue, config, conversation
    finally:
        client.delete(*keys)
        client.close()


def test_fifo_claim_is_retained_across_consumer_connection_loss(delivery_queue):
    queue, config, conversation = delivery_queue
    ids = [
        queue.enqueue({"event": value}, conversation)
        for value in ("first", "second", "third")
    ]
    oldest = queue.claim()
    assert oldest is not None and oldest.message["id"] == ids[0]
    assert queue.pending_count() == 2
    assert queue.redis.lrange(queue.PROCESSING_KEY, 0, -1) == [oldest.raw]
    # A worker can disappear in processing (or lose its connection during an
    # ambiguous claim response). A new connection sees the same raw delivery.
    queue.redis.close()
    successor = ProposalQueue(config)
    try:
        assert successor.claim() == oldest
        assert successor.claim() == oldest  # transient application failure
        assert successor.pending_count() == 2
        assert successor.ack(oldest)
        assert not successor.ack(oldest)
        for message_id in ids[1:]:
            claim = successor.claim()
            assert claim is not None and claim.message["id"] == message_id
            assert successor.ack(claim)
        assert successor.pending_count() == 0
        assert successor.redis.llen(successor.PROCESSING_KEY) == 0
    finally:
        successor.redis.close()


def test_claim_response_lost_after_move_is_recoverable(delivery_queue, monkeypatch):
    queue, config, conversation = delivery_queue
    first_id = queue.enqueue({"event": "first"}, conversation)
    second_id = queue.enqueue({"event": "second"}, conversation)
    original = queue.redis.blmove

    def move_then_disconnect(*args, **kwargs):
        original(*args, **kwargs)
        raise redis.exceptions.ConnectionError(
            "response lost after Redis committed move"
        )

    monkeypatch.setattr(queue.redis, "blmove", move_then_disconnect)
    with pytest.raises(redis.exceptions.ConnectionError):
        queue.claim()
    successor = ProposalQueue(config)
    try:
        assert successor.pending_count() == 1
        for expected_id in (first_id, second_id):
            claim = successor.claim()
            assert claim is not None and claim.message["id"] == expected_id
            assert successor.ack(claim)
        assert successor.pending_count() == 0
        assert successor.redis.llen(successor.PROCESSING_KEY) == 0
    finally:
        successor.redis.close()


def test_abandoned_claims_recover_ahead_of_new_pending_in_fifo_order(delivery_queue):
    queue, _, conversation = delivery_queue
    ids = [
        queue.enqueue({"event": value}, conversation)
        for value in ("first", "second", "third")
    ]
    # Simulate a processing list left by an interrupted previous owner.
    for _ in range(2):
        assert queue.redis.lmove(queue.QUEUE_KEY, queue.PROCESSING_KEY, "RIGHT", "LEFT")
    ids.append(queue.enqueue({"event": "fourth"}, conversation))
    assert queue.recover_abandoned() == 2
    assert queue.recover_abandoned() == 0
    assert queue.redis.llen(queue.PROCESSING_KEY) == 0
    assert queue.pending_count() == 4
    for message_id in ids:
        claim = queue.claim()
        assert claim is not None and claim.message["id"] == message_id
        assert queue.ack(claim)


def test_ack_removes_only_one_exact_oldest_processing_copy(delivery_queue):
    queue, _, _ = delivery_queue
    same = b'{ "id": "same", "payload": {} }'
    other = b'{"id":"different","payload":{}}'
    queue.redis.rpush(queue.PROCESSING_KEY, same, other, same)
    claim = queue.claim()
    assert claim is not None and claim.raw == same
    assert queue.ack(claim)
    assert queue.redis.lrange(queue.PROCESSING_KEY, 0, -1) == [same, other]
    next_claim = queue.claim()
    assert next_claim is not None and next_claim.raw == other


def test_dead_letter_is_lossless_and_failure_leaves_processing_claim(delivery_queue):
    queue, _, _ = delivery_queue
    malformed = b"\xff\x00broken-json"
    queue.redis.lpush(queue.QUEUE_KEY, malformed)
    claim = queue.claim()
    assert claim is not None and claim.raw == malformed and claim.error
    # A dead-letter storage failure must not ack the original item.
    queue.redis.set(queue.DEAD_LETTER_KEY, "wrong key type")
    with pytest.raises(redis.exceptions.ResponseError):
        queue.reject(claim, claim.error)
    assert queue.claim() == claim
    queue.redis.delete(queue.DEAD_LETTER_KEY)
    assert queue.reject(claim, claim.error)
    assert not queue.reject(claim, claim.error)
    assert queue.redis.llen(queue.PROCESSING_KEY) == 0
    [record] = queue.redis.lrange(queue.DEAD_LETTER_KEY, 0, -1)
    dead_letter = json.loads(record)
    assert dead_letter["raw_encoding"] == "base64"
    assert base64.b64decode(dead_letter["raw"]) == malformed
    assert dead_letter["reason"] == claim.error


def generation(timestamp: int, request: str, stage: int) -> str:
    token = hashlib.sha256(request.encode()).hexdigest()
    return f"{timestamp:020d}:{token}:{stage:02d}"


def test_direct_recall_is_independent_of_graph_order_and_retry(delivery_queue):
    queue, _, conversation = delivery_queue
    key = queue.RECOLLECTION_PREFIX + json.dumps(
        ["life", conversation], separators=(",", ":")
    )
    first = {"generation": generation(1, "first", 0), "evidence": [{"text": "one"}]}
    assert queue.store_recollection("life", conversation, first, 120)
    assert queue.get_context(conversation) == []
    assert queue.redis.get(queue.GENERATION_PREFIX + conversation) is None
    remaining = queue.redis.pttl(key)
    assert 0 < remaining <= 120_000
    assert queue.store_recollection("life", conversation, first, 3600)
    assert not queue.store_recollection(
        "life", conversation, {**first, "evidence": []}, 3600
    )
    assert 0 < queue.redis.pttl(key) <= remaining
    assert queue.store_context(
        conversation, [{"name": "graph"}], generation=generation(1, "first", 1)
    )
    assert json.loads(queue.redis.get(key)) == first

    second = {"generation": generation(2, "second", 0), "evidence": []}
    with ThreadPoolExecutor(2) as pool:
        late = pool.submit(queue.store_recollection, "life", conversation, first, 120)
        miss = pool.submit(queue.store_recollection, "life", conversation, second, 120)
        assert miss.result()
        late.result()
    assert not queue.store_recollection("life", conversation, first, 120)
    assert json.loads(queue.redis.get(key)) == second
    assert queue.get_context(conversation) == [{"name": "graph"}]
    assert queue.store_context(conversation, [], generation=generation(2, "second", 0))
    assert json.loads(queue.redis.get(key)) == second


def test_context_order_generation_retry_empty_completion_and_ttl(delivery_queue):
    queue, _, conversation = delivery_queue
    original = [{"name": "first", "score": 0.1}]
    later = [{"name": "later", "score": 0.2}]
    first = generation(1, "request", 1)
    later_stage = generation(1, "request", 2)
    newer_request = generation(2, "request-other", 1)
    assert queue.store_context(conversation, original, ttl=120)
    assert queue.store_context(conversation, original, ttl=120, generation=first)
    assert queue.store_context(
        conversation, [{"score": 0.1, "name": "first"}], generation=first
    )
    assert not queue.store_context(conversation, later, generation=first)
    assert queue.store_context(conversation, later, ttl=120, generation=later_stage)
    assert not queue.store_context(conversation, original, generation=first)
    assert not queue.store_context(conversation, original)  # old unversioned producer
    assert queue.get_context(conversation) == later
    assert queue.store_context(conversation, [], ttl=120, generation=newer_request)
    assert queue.get_context(conversation) == []
    assert not queue.store_context(conversation, later, generation=later_stage)
    context_key = queue.CONTEXT_PREFIX + conversation
    generation_key = queue.GENERATION_PREFIX + conversation
    assert queue.redis.get(context_key) == b"[]"
    assert queue.redis.get(generation_key) == newer_request.encode()
    ttl_context, ttl_generation = queue.redis.pttl(context_key), queue.redis.pttl(
        generation_key
    )
    assert 0 < ttl_context <= 120_000 and 0 < ttl_generation <= 120_000
    assert abs(ttl_context - ttl_generation) < 100


def test_concurrent_context_publish_keeps_newer_request(delivery_queue):
    queue, _, conversation = delivery_queue
    lower, higher = generation(100, "old", 2), generation(101, "new", 1)
    with ThreadPoolExecutor(max_workers=2) as executor:
        old_write = executor.submit(
            queue.store_context, conversation, [{"name": "old"}], generation=lower
        )
        new_write = executor.submit(
            queue.store_context, conversation, [{"name": "new"}], generation=higher
        )
        old_write.result(timeout=5)
        assert new_write.result(timeout=5)
    assert queue.get_context(conversation) == [{"name": "new"}]
    assert queue.redis.get(queue.GENERATION_PREFIX + conversation) == higher.encode()


@pytest.mark.parametrize("assistant_first", [False, True])
@pytest.mark.parametrize("assistant_has_graph", [False, True])
def test_same_request_keeps_user_association_and_latest_graph(
    delivery_queue, assistant_first, assistant_has_graph
):
    queue, _, conversation = delivery_queue
    user_generation = generation(10, "one", 0)
    assistant_generation = generation(10, "one", 1)
    user_association = {
        "kind": "association",
        "name": "Madrid 🦉",
        "association": {
            "evidence": [{"text": "retained\ntext", "fields": [], "extra": {}}]
        },
    }
    user = [{"name": "user graph"}, user_association]
    assistant = [{"name": "assistant graph"}] if assistant_has_graph else []
    if assistant_first:
        assert queue.store_context(
            conversation, assistant, ttl=120, generation=assistant_generation
        )
        assert queue.store_context(
            conversation, user, ttl=3600, generation=user_generation
        )
    else:
        assert queue.store_context(
            conversation, user, ttl=3600, generation=user_generation
        )
        assert queue.store_context(
            conversation, assistant, ttl=120, generation=assistant_generation
        )
    assert queue.get_context(conversation) == assistant + [user_association]
    context_key = queue.CONTEXT_PREFIX + conversation
    generation_key = queue.GENERATION_PREFIX + conversation
    stages_key = queue.STAGES_PREFIX + conversation
    assert queue.redis.get(generation_key) == assistant_generation.encode()
    keys = (context_key, generation_key, stages_key)
    # Stage retries preserve the combined result and its original expiration.
    prior_ttl = queue.redis.pttl(generation_key)
    assert queue.store_context(conversation, user, ttl=3600, generation=user_generation)
    assert queue.store_context(
        conversation, assistant, ttl=3600, generation=assistant_generation
    )
    assert not queue.store_context(
        conversation, [{"name": "conflict"}], generation=user_generation
    )
    assert not queue.store_context(
        conversation, [{"name": "conflict"}], generation=assistant_generation
    )
    assert queue.get_context(conversation) == assistant + [user_association]
    ttls = [queue.redis.pttl(key) for key in keys]
    assert all(0 < value <= prior_ttl <= 120_000 for value in ttls)
    assert max(ttls) - min(ttls) < 100

    newer = generation(11, "two", 0)
    assert queue.store_context(conversation, [{"name": "new graph"}], generation=newer)
    assert not queue.store_context(conversation, user, generation=user_generation)
    assert not queue.store_context(
        conversation, assistant, generation=assistant_generation
    )
    assert queue.get_context(conversation) == [{"name": "new graph"}]
    assert queue.redis.get(generation_key) == newer.encode()


@pytest.mark.parametrize("identical", [False, True])
def test_concurrent_stages_merge_distinct_associations_only_once(
    delivery_queue, identical
):
    queue, _, conversation = delivery_queue
    user_association = {"kind": "association", "name": "one"}
    assistant_association = (
        user_association if identical else {"kind": "association", "name": "two"}
    )
    user = [{"name": "user graph"}, user_association]
    assistant = [{"name": "assistant graph"}, assistant_association]
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(
            queue.store_context, conversation, user, generation=generation(1, "turn", 0)
        )
        second = executor.submit(
            queue.store_context,
            conversation,
            assistant,
            generation=generation(1, "turn", 1),
        )
        assert first.result(timeout=5)
        assert second.result(timeout=5)
    expected = [assistant[0], user_association]
    if not identical:
        expected.append(assistant_association)
    assert queue.get_context(conversation) == expected


def test_upgrade_legacy_graph_context_without_stage_fragments(delivery_queue):
    queue, _, conversation = delivery_queue
    user_generation = generation(1, "turn", 0)
    assistant_generation = generation(1, "turn", 1)
    graph = [{"name": "legacy assistant context"}]
    # #154 published only the graph context and its generation.
    queue.redis.setex(
        queue.CONTEXT_PREFIX + conversation,
        120,
        json.dumps(graph, separators=(",", ":")),
    )
    queue.redis.setex(queue.GENERATION_PREFIX + conversation, 120, assistant_generation)
    association = {"kind": "association", "name": "late user association"}
    assert queue.store_context(conversation, [association], generation=user_generation)
    assert queue.get_context(conversation) == graph + [association]
    assert (
        queue.redis.get(queue.GENERATION_PREFIX + conversation)
        == assistant_generation.encode()
    )


def test_handoff_preserves_vectors_and_fifo_after_lost_reply_and_restart(
    delivery_queue, monkeypatch
):
    intake, config, conversation = delivery_queue
    first = intake.enqueue({"embedding": [0.1, 0.9]}, conversation)
    second = intake.enqueue({"embedding": [0.2, 0.8]}, conversation)
    a = intake.claim()
    assert a and a.message["id"] == first
    original = intake.redis.eval

    def commit_then_disconnect(*args):
        assert original(*args) == 1
        raise redis.ConnectionError("lost response to handoff")

    with monkeypatch.context() as m:
        m.setattr(intake.redis, "eval", commit_then_disconnect)
        with pytest.raises(redis.ConnectionError):
            intake.handoff(a)

    b = intake.claim()
    assert b and b.message["id"] == second
    assert not intake.handoff(a)
    assert intake.claim() == b
    assert intake.handoff(b)
    graph = GraphProposalQueue(intake)
    assert graph.claim() == a
    # Replace the consumer after a move and a claim, before graph completion.
    successor = ProposalQueue(config)
    try:
        assert successor.pending_count() == 0
        assert successor.redis.llen(successor.PROCESSING_KEY) == 0
        recovered = GraphProposalQueue(successor)
        assert recovered.recover_abandoned() == 1
        for original_claim in (a, b):
            assert recovered.claim() == original_claim
            assert recovered.ack(original_claim)
        assert recovered.pending_count() == 0
        assert successor.redis.llen(recovered.PROCESSING_KEY) == 0
    finally:
        successor.redis.close()


def test_failed_handoff_keeps_exact_intake_claim(delivery_queue):
    intake, _, conversation = delivery_queue
    intake.enqueue({"name": "retained"}, conversation)
    claim = intake.claim()
    assert claim
    intake.redis.set(GraphProposalQueue.QUEUE_KEY, b"bad destination type")
    with pytest.raises(redis.ResponseError, match="WRONGTYPE"):
        intake.handoff(claim)
    assert intake.claim() == claim
    assert intake.redis.get(GraphProposalQueue.QUEUE_KEY) == b"bad destination type"


def test_speech_routing_and_peek_preserve_fifo_across_redis_disconnect(delivery_queue):
    intake, config, _ = delivery_queue
    chats = ["a", "a", "d"]
    lanes = {q.QUEUE_KEY: q for q in (SpeechQueue(intake, i) for i in range(2))}
    assert SpeechQueue.pending_key("a") != SpeechQueue.pending_key("d")
    for i, chat in enumerate(chats):
        intake.enqueue({"order": i}, chat)
    peeked = intake.peek(2)
    assert len(peeked) == 2 and intake.pending_count() == 3
    for i, chat in enumerate(chats):
        claim = intake.claim()
        assert claim and claim.message["payload"]["order"] == i
        if i < 2:
            assert claim == peeked[i]
        assert intake.handoff_speech(claim, chat)
        assert not intake.handoff_speech(claim, chat)
    blocked = lanes[SpeechQueue.pending_key("a")]
    assert blocked.claim() == peeked[0]
    other = lanes[SpeechQueue.pending_key("d")]
    later = other.claim()
    assert later.message["payload"]["order"] == 2 and other.ack(later)
    successor = ProposalQueue(config)
    try:
        recovered = next(
            q
            for q in (SpeechQueue(successor, i) for i in range(2))
            if q.QUEUE_KEY == blocked.QUEUE_KEY
        )
        assert recovered.recover_abandoned() == 1
        for original in peeked:
            assert recovered.claim() == original and recovered.ack(original)
    finally:
        successor.redis.close()


def test_speech_recovers_after_admission_and_after_publication(
    delivery_queue, isolated_life, monkeypatch
):
    queue, _, chat = delivery_queue
    driver, life = isolated_life
    store = Neo4jExperienceStore(driver)
    scope = json.dumps([life, chat], separators=(",", ":"))
    key = queue.RECOLLECTION_PREFIX + scope
    lane = next(
        q
        for q in (SpeechQueue(queue, i) for i in range(2))
        if q.QUEUE_KEY == SpeechQueue.pending_key(chat)
    )
    start = datetime.now(UTC)
    events = []
    for i in range(2):
        request = str(uuid4())
        when = (start + timedelta(seconds=i)).isoformat()
        event = user_observation_id(chat, request)
        events.append(event)
        message = dict(
            version=1,
            id=str(uuid4()),
            kind="experience",
            experience_kind="observation",
            event_id=event,
            request_id=request,
            conversation_id=chat,
            occurred_at=when,
            created_at=when,
            source="hermes",
            role="user",
            payload={"text": "Bronze ledger"},
        )
        queue.redis.lpush(queue.QUEUE_KEY, json.dumps(message))

    def disconnect(*args):
        raise redis.ConnectionError("interrupted")

    with ThreadPoolExecutor(2) as pool:
        for attempt in range(3):
            memory = ContinuingMemory(store, life, checkpoint_interval=2)
            try:
                service = ConversationDeliveryCoordinator(
                    ExperienceService(memory).coordinator, None
                )
                intake = ProposalWorker(
                    queue,
                    service,
                    graph_queue=GraphProposalQueue(queue),
                    preparation_pool=pool,
                )
                speech = ProposalWorker(lane, service)
                if attempt == 0:
                    with monkeypatch.context() as patch:
                        patch.setattr(queue, "handoff_speech", disconnect)
                        with pytest.raises(redis.ConnectionError):
                            intake._process_claim()
                    assert memory.sequence == 1 and lane.pending_count() == 0
                elif attempt == 1:
                    intake._process_claim()
                    intake._process_claim()
                    assert memory.sequence == lane.pending_count() == 2
                    with monkeypatch.context() as patch:
                        patch.setattr(lane, "ack", disconnect)
                        with pytest.raises(redis.ConnectionError):
                            speech._process_claim()
                    first = queue.redis.get(key)
                    assert json.loads(first)["cue_event_id"] == events[0]
                    assert not json.loads(first)["evidence"]
                else:
                    speech._process_claim()
                    assert queue.redis.get(key) == first
                    speech._process_claim()
                    last = json.loads(queue.redis.get(key))
                    assert last["cue_event_id"] == events[1]
                    assert [q["event_id"] for q in last["evidence"]] == events[:1]
                    assert memory.sequence == 2
                    for work in (queue, lane):
                        assert (
                            work.pending_count()
                            == queue.redis.llen(work.PROCESSING_KEY)
                            == 0
                        )
                    queue.redis.delete(key)
            finally:
                memory.close()
