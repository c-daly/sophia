"""Slow verified reads survive a poll boundary without crossing ownership."""

import asyncio
from threading import Event

import httpx
import pytest
from fastapi import FastAPI
from logos_events.language import ConversationMessagePage

from sophia.api import conversations
from sophia.cognition.experience_store import (
    AdmissionInProgress,
    CorruptExperienceStore,
    OwnershipError,
)

pytestmark = pytest.mark.unit


class Reader:
    life_id = "active"
    available = True

    def __init__(self):
        self.started = Event()
        self.release = Event()
        self.calls = []
        self.failure = None

    def check_readable(self, conversation_id):
        if not self.available:
            raise OwnershipError("fixture")
        return 0

    def page(self, conversation_id, *, after_sequence, limit, time_budget):
        self.calls.append((conversation_id, after_sequence, limit))
        self.started.set()
        assert self.release.wait(5)
        if self.failure:
            raise self.failure
        return ConversationMessagePage(
            conversation_id=conversation_id,
            life_id=self.life_id,
            through_sequence=after_sequence + 3,
            next_sequence=after_sequence + 3,
            has_more=False,
            messages=(),
        )


@pytest.fixture
async def reader(monkeypatch):
    owner = Reader()
    reads = conversations.TranscriptReads(owner)
    monkeypatch.setattr(conversations, "_POLL_BUDGET", 0.05)
    try:
        yield owner, reads
    finally:
        owner.release.set()
        await reads.close()


async def test_same_cursor_joins_slow_verification_then_consumes_it(
    reader, monkeypatch
):
    owner, reads = reader
    monkeypatch.setenv("SOPHIA_API_TOKEN", "test-owner")
    app = FastAPI()
    app.include_router(conversations.router)
    app.state.conversation_transcript = reads
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://fixture",
        headers={"Authorization": "Bearer test-owner"},
    ) as client:

        async def poll(life="active"):
            return await client.get(
                "/conversations/messages",
                params={"conversation_id": "one", "life_id": life, "after_sequence": 8},
            )

        first, second = await asyncio.gather(poll(), poll())
        assert first.status_code == second.status_code == 503
        assert first.headers["Retry-After"] == "1"
        assert (await poll("inactive")).status_code == 409
        assert owner.calls == [("one", 8, 50)]
        owner.release.set()
        page = await poll()
        assert page.status_code == 200
        assert page.json()["next_sequence"] == 11
        assert "Retry-After" not in page.headers
        assert len(owner.calls) == 1
        assert not reads._expirations
        # An empty poll is never a permanent answer to a growing conversation.
        assert (await poll()).status_code == 200
        assert len(owner.calls) == 2


async def test_cancelled_waiter_leaves_the_read_for_a_retry(reader, monkeypatch):
    owner, reads = reader
    monkeypatch.setattr(conversations, "_POLL_BUDGET", 3)
    task = asyncio.create_task(reads.poll("one", 12, 1))
    assert await asyncio.to_thread(owner.started.wait, 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    owner.release.set()
    assert (await reads.poll("one", 12, 1)).next_sequence == 15
    assert owner.calls == [("one", 12, 1)]


async def test_bounded_pending_reads_do_not_alias_other_scopes(reader, monkeypatch):
    owner, reads = reader
    monkeypatch.setattr(conversations, "_MAX_READS", 2)
    pending = await asyncio.gather(reads.poll("one", 1, 1), reads.poll("two", 1, 1))
    assert pending == [None, None]
    assert await reads.poll("one", 2, 1) is None
    assert await reads.poll("one", 1, 2) is None
    assert len(owner.calls) == 2
    owner.release.set()
    assert (await reads.poll("two", 1, 1)).conversation_id == "two"
    assert (await reads.poll("one", 1, 1)).conversation_id == "one"
    assert (await reads.poll("one", 2, 1)).next_sequence == 5
    assert (await reads.poll("one", 1, 2)).next_sequence == 4
    assert len(owner.calls) == 4


async def test_dropped_reply_expires_and_retry_checks_again(reader, monkeypatch):
    owner, reads = reader
    monkeypatch.setattr(conversations, "_HANDOFF_SECONDS", 0.0)
    assert await reads.poll("one", 12, 1) is None
    owner.release.set()
    async with asyncio.timeout(2):
        while reads._reads:
            await asyncio.sleep(0.005)
    assert (await reads.poll("one", 12, 1)).next_sequence == 15
    assert len(owner.calls) == 2


async def test_error_and_ownership_loss_cannot_supply_stale_results(reader):
    owner, reads = reader
    owner.release.set()
    owner.failure = CorruptExperienceStore("fixture")
    with pytest.raises(CorruptExperienceStore):
        await reads.poll("one", 1, 1)
    owner.failure = None
    owner.started.clear()
    owner.release.clear()
    task = asyncio.create_task(reads.poll("one", 1, 1))
    assert await asyncio.to_thread(owner.started.wait, 1)
    owner.available = False
    owner.release.set()
    with pytest.raises(OwnershipError):
        await task
    with pytest.raises(OwnershipError):
        await reads.poll("one", 1, 1)


async def test_late_error_reaches_the_next_poll_once(reader):
    owner, reads = reader
    owner.failure = CorruptExperienceStore("delayed failure")
    assert await reads.poll("one", 8, 1) is None
    owner.release.set()
    async with asyncio.timeout(2):
        while not reads._expirations:
            await asyncio.sleep(0.005)
    owner.failure = None
    with pytest.raises(CorruptExperienceStore):
        await reads.poll("one", 8, 1)
    assert len(owner.calls) == 1
    assert (await reads.poll("one", 8, 1)).next_sequence == 11
    assert len(owner.calls) == 2
    assert not reads._expirations


@pytest.mark.parametrize("busy_at", ["entry", "verification", "handoff"])
async def test_brief_admission_finishes_in_one_poll(reader, monkeypatch, busy_at):
    owner, reads = reader
    owner.release.set()
    monkeypatch.setattr(conversations, "_POLL_BUDGET", 1)
    check, page = owner.check_readable, owner.page
    conflicts = []

    def busy_once(stage):
        if busy_at == stage and not conflicts:
            conflicts.append(stage)
            raise AdmissionInProgress("brief append")

    def check_readable(chat):
        busy_once("handoff" if owner.calls else "entry")
        return check(chat)

    def verify(*args, **kwargs):
        result = page(*args, **kwargs)
        busy_once("verification")
        return result

    monkeypatch.setattr(owner, "check_readable", check_readable)
    monkeypatch.setattr(owner, "page", verify)
    result = await reads.poll("one", 1, 100)
    assert result.next_sequence == 4
    assert conflicts == [busy_at]
    assert len(owner.calls) == (2 if busy_at == "verification" else 1)
    assert not reads._reads and not reads._expirations


async def test_admission_retry_keeps_one_deadline_and_stops_on_lease_loss(
    reader, monkeypatch
):
    owner, reads = reader
    deadlines = []

    async def check(key, deadline):
        deadlines.append(deadline)
        if len(deadlines) == 1:
            raise AdmissionInProgress("busy")
        raise OwnershipError("lost")

    monkeypatch.setattr(conversations, "_POLL_BUDGET", 1)
    monkeypatch.setattr(reads, "_poll_once", check)
    with pytest.raises(OwnershipError, match="lost"):
        await reads.poll("one", 0, 1)
    assert len(deadlines) == 2 and deadlines[0] == deadlines[1]
    assert not owner.calls


async def test_busy_writer_cannot_extend_poll_or_serve_unverified_data(
    reader, monkeypatch
):
    owner, reads = reader
    monkeypatch.setattr(conversations, "_ADMISSION_GRACE", 5.0)

    def busy(chat):
        raise AdmissionInProgress("still writing")

    monkeypatch.setattr(owner, "check_readable", busy)
    with pytest.raises(AdmissionInProgress):
        await asyncio.wait_for(reads.poll("one", 0, 1), timeout=0.5)
    assert not owner.calls and not reads._reads


async def test_close_joins_the_last_read_before_driver_teardown(reader):
    owner, reads = reader
    assert await reads.poll("one", 1, 1) is None
    closing = asyncio.create_task(reads.close())
    await asyncio.sleep(0)
    assert not closing.done()
    with pytest.raises(OwnershipError):
        await reads.poll("one", 1, 1)
    owner.release.set()
    await asyncio.wait_for(closing, 2)
    assert not reads._reads
    assert not reads._expirations


async def test_cancelled_close_and_cleanup_join_the_same_worker(reader):
    owner, reads = reader
    assert await reads.poll("one", 1, 1) is None
    assert owner.started.is_set()
    closing = asyncio.create_task(reads.close())
    await asyncio.sleep(0)
    closing.cancel()
    cleanup = asyncio.create_task(reads.close())
    try:
        await asyncio.sleep(0)
        assert not cleanup.done()
        assert not closing.done()
        with pytest.raises(OwnershipError):
            await reads.poll("one", 1, 1)
    finally:
        owner.release.set()
        await asyncio.wait_for(cleanup, 2)
        with pytest.raises(asyncio.CancelledError):
            await closing
    assert not reads._reads
    assert not reads._expirations
