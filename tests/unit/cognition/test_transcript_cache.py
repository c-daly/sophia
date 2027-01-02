"""A cache hit may replace a verified readback, never the owner's cursor."""

import asyncio
from threading import Event
from unittest.mock import MagicMock

import pytest
from redis.exceptions import ConnectionError

from sophia.api.conversations import TranscriptReads
from sophia.cognition.continuing_memory import ContinuingMemory
from sophia.cognition.conversation_transcript import ConversationTranscript
from sophia.cognition.experience_store import (
    AdmissionInProgress,
    CorruptExperienceStore,
    OwnershipError,
)
from sophia.cognition.transcript_cache import TranscriptCache
from test_followup_realization import DeliveryJournal
from test_language_decisions import (
    CONVERSATION,
    LIFE,
    OBSERVED_AT,
    coordinator,
    observation,
)

pytestmark = pytest.mark.unit


def speech(event, chat=CONVERSATION):
    return observation(
        event, event + "-request", "Hello " + event, OBSERVED_AT
    ).model_copy(update={"conversation_id": chat})


@pytest.fixture
def owner():
    journal = DeliveryJournal()
    memory = ContinuingMemory(journal, LIFE)
    service = coordinator(memory)
    redis = MagicMock()
    entries = {}

    def put(key, value, *, ex):
        assert 0 < ex <= 300
        entries[key] = value

    redis.pipeline.return_value.__enter__.return_value.set.side_effect = put
    redis.mget.side_effect = lambda keys: [entries.get(key) for key in keys]
    replay = ConversationTranscript(service, journal, TranscriptCache(redis))
    service.admit(speech("first"))
    try:
        yield journal, memory, service, redis, entries, replay
    finally:
        memory.close()


async def test_verified_history_during_unrelated_admission(owner, monkeypatch):
    journal, memory, service, _, entries, replay = owner
    reads = TranscriptReads(replay)
    expected = await reads.poll(CONVERSATION, 0, 100)
    assert expected.messages[0].text == "Hello first" and len(entries) == 1
    started, release = Event(), Event()
    complete = journal.complete

    def pause(*args):
        started.set()
        assert release.wait(5)
        return complete(*args)

    monkeypatch.setattr(journal, "complete", pause)
    admission = asyncio.create_task(
        asyncio.to_thread(service.admit, speech("next", "other"))
    )
    try:
        assert await asyncio.to_thread(started.wait, 3)
        assert not memory.available
        with pytest.raises(AdmissionInProgress):
            service.check_readable()
        with pytest.raises(AdmissionInProgress):
            await reads.poll("other", 0, 100)
        with monkeypatch.context() as warm:
            warm.setattr(replay, "_message", lambda *a: pytest.fail("warm readback"))
            assert (
                await asyncio.wait_for(reads.poll(CONVERSATION, 0, 100), 1) == expected
            )
            assert not admission.done()
            warm.setattr(memory, "_lease_healthy", False)
            with pytest.raises(OwnershipError):
                await reads.poll(CONVERSATION, 0, 100)
    finally:
        release.set()
        await admission
        await reads.close()
    assert replay.page(CONVERSATION).through_sequence == 2
    assert [m.text for m in replay.page("other").messages] == ["Hello next"]


@pytest.mark.parametrize("failure", ["forge", "swap", "expired", "offline", "restart"])
def test_cache_misses_require_verified_readback(owner, monkeypatch, failure):
    journal, _, service, redis, entries, replay = owner
    service.admit(speech("second"))
    expected = replay.page(CONVERSATION)
    assert len(entries) == 2
    first, last = entries
    if failure == "forge":
        entries[first] = entries[first].replace(b"Hello first", b"other words")
    elif failure == "swap":
        entries[first] = entries[last]
    elif failure == "expired":
        entries.clear()
    elif failure == "offline":
        redis.mget.side_effect = ConnectionError()
        redis.pipeline.side_effect = ConnectionError()
    else:
        replay = ConversationTranscript(service, journal, TranscriptCache(redis))
    slow = MagicMock(wraps=replay._message)
    monkeypatch.setattr(replay, "_message", slow)
    assert replay.page(CONVERSATION) == expected
    assert slow.call_count == (1 if failure in ("forge", "swap") else 2)


def test_cache_never_decides_scope_cursor_or_readiness(owner, monkeypatch):
    journal, memory, service, _, _, replay = owner
    first = replay.page(CONVERSATION)
    service.admit(speech("other", "other"))
    service.admit(speech("second"))
    service.admit(speech("first"))
    page = replay.page(CONVERSATION, limit=1)
    assert page.messages == first.messages and page.has_more
    assert page.through_sequence == 3 and page.next_sequence == 1
    assert [
        m.event_id for m in replay.page(CONVERSATION, after_sequence=1).messages
    ] == ["second"]
    assert not replay.page("unknown").messages
    with pytest.raises(ValueError):
        replay.page(CONVERSATION, after_sequence=4)
    with monkeypatch.context() as failed:
        failed.setattr(memory, "_dirty", True)
        with pytest.raises(OwnershipError):
            replay.page(CONVERSATION)
    journal.metadata["first"]["request_id"] = "changed"
    with pytest.raises(CorruptExperienceStore):
        replay.page(CONVERSATION)


def test_failed_admission_cannot_keep_cache_readable(owner, monkeypatch):
    journal, _, service, _, _, replay = owner
    assert replay.page(CONVERSATION).messages
    with monkeypatch.context() as failed:
        failed.setattr(journal, "complete", MagicMock(side_effect=RuntimeError("lost")))
        with pytest.raises(RuntimeError, match="lost"):
            service.admit(speech("interrupted", "other"))
        with pytest.raises(OwnershipError):
            replay.page(CONVERSATION)
    service.ensure_ready()
    assert replay.page(CONVERSATION).through_sequence == 2
