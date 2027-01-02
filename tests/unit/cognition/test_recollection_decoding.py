"""Exercise owner-verified recollection without a graph or a live Redis server."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from unittest.mock import MagicMock

import pytest
from redis.exceptions import ConnectionError

from sophia.cognition.continuing_memory import ContinuingMemory
from sophia.cognition.experience_store import OwnershipError
from sophia.cognition.transcript_cache import TranscriptCache
from sophia.ingestion.conversation_delivery import ConversationDeliveryCoordinator
from test_continuing_memory import JournalDouble, coordinator
from test_conversation_recollection import speech

pytestmark = pytest.mark.unit


@pytest.fixture
def owner():
    memory = ContinuingMemory(JournalDouble(), "test-life")
    try:
        service = coordinator(memory)
        serial = ConversationDeliveryCoordinator(service, None)
        priors = tuple(
            serial.process_message(speech(i, text, role=role)).receipt
            for i, text, role in [
                (1, "First " + "Ω" * 1030 + "omitted-tail", "user"),
                (2, "Second", "assistant"),
                (3, "Third", "user"),
            ]
        )
        cue = serial.process_message(speech(4, "Unrelated")).receipt
        observation = service.readback(cue).experience
        expected = serial._recollection(observation, cue, priors)
        redis = MagicMock()
        entries = {}
        redis.mget.side_effect = lambda keys: [entries.get(k) for k in keys]

        def save(key, value, *, ex):
            assert ex == 300 and key.startswith("logos:sophia:quote:v1:")
            entries[key] = value

        redis.pipeline.return_value.__enter__.return_value.set.side_effect = save
        with ThreadPoolExecutor(max_workers=3) as pool:
            intake = ConversationDeliveryCoordinator(
                service,
                None,
                recollection_pool=pool,
                quote_cache=TranscriptCache(redis),
            )
            yield intake, observation, cue, priors, expected, redis, entries
    finally:
        memory.close()


def test_parallel_order_and_mixed_hits(owner, monkeypatch):
    intake, observation, cue, priors, expected, redis, entries = owner
    decoder = intake._experiences._decoder
    actual = decoder.decode
    ready = Barrier(3, timeout=10)
    third = Event()

    def concurrent(item):
        ready.wait()
        if item.receipt == priors[0]:
            assert third.wait(10)
        result = actual(item)
        if item.receipt == priors[2]:
            third.set()
        return result

    monkeypatch.setattr(decoder, "decode", concurrent)
    assert intake._recollection(observation, cue, priors) == expected
    assert redis.mget.call_count == redis.pipeline.call_count == 1
    assert len(entries) == 3 and expected["evidence"][0]["truncated"]
    assert all(
        b"omitted-tail" not in v and b"Hidden history" not in v
        for v in entries.values()
    )
    slow = MagicMock(wraps=actual)
    monkeypatch.setattr(decoder, "decode", slow)
    assert intake._recollection(observation, cue, priors) == expected
    slow.assert_not_called()
    del entries[list(entries)[1]]
    assert intake._recollection(observation, cue, priors) == expected
    assert slow.call_count == 1 and slow.call_args.args[0].receipt == priors[1]
    assert redis.pipeline.call_count == 2


@pytest.mark.parametrize(
    "fault", ["expired", "offline", "swapped", "modified", "restart"]
)
def test_missing_quotes_are_decoded_again(owner, monkeypatch, fault):
    intake, observation, cue, priors, expected, redis, entries = owner
    assert intake._recollection(observation, cue, priors) == expected
    first, second, _ = entries
    if fault == "expired":
        entries.clear()
    elif fault == "offline":
        redis.mget.side_effect = ConnectionError()
        redis.pipeline.side_effect = ConnectionError()
    elif fault == "swapped":
        entries[first] = entries[second]
    elif fault == "modified":
        entries[first] = entries[first].replace(b"First", b"False")
    else:
        intake._quote_cache = TranscriptCache(redis)
    decoder = intake._experiences._decoder
    slow = MagicMock(wraps=decoder.decode)
    monkeypatch.setattr(decoder, "decode", slow)
    assert intake._recollection(observation, cue, priors) == expected
    assert slow.call_count == (1 if fault in ("modified", "swapped") else 3)


def test_hits_keep_scope_time_and_live_verification(owner, monkeypatch):
    intake, observation, cue, priors, expected, _, entries = owner
    assert intake._recollection(observation, cue, priors) == expected
    cache = intake._quote_cache
    assert not cache.lookup_quotes("other", priors)
    assert not cache.lookup_quotes(
        "chat", (priors[0].model_copy(update={"source_digest": "0" * 64}),)
    )
    repeated = observation.model_copy(update={"request_id": "request-2"})
    assert [
        e["sequence"] for e in intake._recollection(repeated, cue, priors)["evidence"]
    ] == [1, 3]
    earlier = observation.model_copy(update={"occurred_at": priors[0].occurred_at})
    assert (
        intake._recollection(earlier, cue, priors)["evidence"]
        == expected["evidence"][:1]
    )
    # Warm entries do not authorize missing receipts or a fenced owner.
    memory = intake._experiences._memory
    with monkeypatch.context() as m:
        m.delitem(memory._receipts, priors[0].whole_digest)
        with pytest.raises(ValueError, match="absent"):
            intake._recollection(observation, cue, priors)
    with monkeypatch.context() as m:
        m.setattr(memory, "_lease_healthy", False)
        with pytest.raises(OwnershipError):
            intake._recollection(observation, cue, priors)


def test_failed_decode_joins_siblings_and_writes_nothing(owner, monkeypatch):
    intake, observation, cue, priors, expected, _, entries = owner
    decoder = intake._experiences._decoder
    actual = decoder.decode
    ready = Barrier(3, timeout=10)
    finished = []

    def fail(item):
        ready.wait()
        if item.receipt == priors[0]:
            raise ValueError("decode failed")
        result = actual(item)
        finished.append(item.receipt.sequence)
        return result

    with monkeypatch.context() as m:
        m.setattr(decoder, "decode", fail)
        with pytest.raises(ValueError, match="decode failed"):
            intake._recollection(observation, cue, priors)
        assert sorted(finished) == [2, 3] and entries == {}
    assert intake._recollection(observation, cue, priors) == expected
