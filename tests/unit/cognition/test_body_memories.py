"""One native query across independent ordinary memory owners."""

import asyncio
from threading import Barrier, Event

import pytest

from sophia.cognition.body_memories import BodyMemories
from sophia.cognition.continuing_memory import ContinuingMemory
from sophia.cognition.experience_service import ExperienceService
from tests.unit.cognition.test_body_observations import Stationary
from tests.unit.cognition.test_continuing_memory import JournalDouble

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.fixture
def stores(monkeypatch):
    journals = {}

    async def start(driver, database, life_id, **kwargs):
        if life_id == "body:offline":
            raise ConnectionError()
        journal = journals.setdefault(life_id, JournalDouble(life_id))
        return ExperienceService(ContinuingMemory(journal, life_id, **kwargs))

    monkeypatch.setattr(ExperienceService, "start", start)
    return journals


def capture(memories, name, reading, session_id):
    body = Stationary(name, session_id)
    body.reply["observation"]["imu"] = reading
    body.reply["sensor_status"] = {}
    with memories.session(name, body) as session:
        return session.observe()


async def test_collision_and_wrong_connection_are_explicit(stores):
    with pytest.raises(ValueError, match="duplicate"):
        await BodyMemories.start(None, "db", ["A", "A"])
    assert not stores
    memories = await BodyMemories.start(None, "db", ["A", "B"])
    try:
        with pytest.raises(ValueError, match="owner"):
            with memories.session("A", Stationary("B")):
                pytest.fail("mismatched connection admitted")
        with memories.session("A", Stationary("A")) as old:
            with pytest.raises(ValueError, match="connected"):
                with memories.session("A", Stationary("A", "second")):
                    pytest.fail("concurrent name collision")
        with pytest.raises(RuntimeError):
            old.observe()
    finally:
        await memories.close()
    assert not any(s.entries for s in stores.values())


@pytest.mark.parametrize("order", [("A", "B"), ("B", "A")])
async def test_one_query_preserves_ties_conflicts_and_measurement_attachments(
    stores, order
):
    readings = {order[0]: [7, 1], order[1]: [2, 4]}
    live = await BodyMemories.start(None, "db", ["A", "B", "empty"])
    try:
        for name in order:
            capture(live, name, readings[name], "same-session-text")
        # Identical evidence from one more session must remain individually readable.
        capture(live, "A", readings["A"], "next")
        capture(live, "B", [8, 2], "next")
    finally:
        await live.close()
    memories = await BodyMemories.start(None, "db", ["B", "empty", "A", "offline"])
    try:
        result = await memories.recall(sensor="imu")
        assert result["A"].status == "supported"
        assert result["B"].status == "ambiguous"
        assert result["empty"].status == "no_match"
        assert result["offline"].status == "unavailable"
        for name in ("A", "B"):
            events = [item.experience for item in result[name].evidence]
            assert len(events) == 2
            assert {e.life_id for e in events} == {"body:" + name}
            assert {e.content["body_id"] for e in events} == {name}
            assert {
                e.conversation_id: e.content["samples"]["imu"]["value"] for e in events
            } == {
                "same-session-text": readings[name],
                "next": readings[name] if name == "A" else [8, 2],
            }
        selected = await memories.recall(["B", "A"], sensor="imu", value=readings["B"])
        assert list(selected) == ["B", "A"]
        assert selected["A"].status == "no_match"
        assert selected["B"].status == "supported"
        assert len(selected["B"].evidence) == 1
        assert (await memories.recall(["B"], sensor="imu", value=[8, 3]))[
            "B"
        ].status == "no_match"
        await memories.close_body("B")
        partial = await memories.recall(["B", "A", "unknown"])
        assert partial["B"].status == partial["unknown"].status == "unavailable"
        assert len(partial["A"].evidence) == 2
    finally:
        await memories.close()
    assert all(store.writer is None for store in stores.values())


async def test_parallel_calls_and_failed_read_do_not_erase_healthy_result(
    stores, monkeypatch
):
    memories = await BodyMemories.start(None, "db", ["A", "B"])
    try:
        capture(memories, "A", [0, 5], "first")
        barrier = Barrier(2, timeout=5)
        original = memories.coordinator("A").recall

        def healthy(cues):
            barrier.wait()
            return original(cues)

        def broken(cues):
            barrier.wait()
            raise ValueError("corrupt reading")

        monkeypatch.setattr(memories.coordinator("A"), "recall", healthy)
        monkeypatch.setattr(memories.coordinator("B"), "recall", broken)
        results = await memories.recall()
        assert results["A"].status == "supported"
        assert results["B"].status == "failed"
        assert results["B"].error == "ValueError"
    finally:
        await memories.close()


async def test_wrong_owner_cannot_be_relabelled_as_a_local_answer(stores, monkeypatch):
    memories = await BodyMemories.start(None, "db", ["A", "B"])
    try:
        capture(memories, "A", [2, 1], "session")
        monkeypatch.setattr(
            memories.coordinator("B"), "recall", memories.coordinator("A").recall
        )
        result = await memories.recall()
        assert result["A"].status == "supported"
        assert result["B"].status == "failed" and not result["B"].evidence
    finally:
        await memories.close()


async def test_unresponsive_source_cannot_erase_a_completed_search(stores, monkeypatch):
    memories = await BodyMemories.start(None, "db", ["empty", "slow"])
    release = Event()
    calls = []
    closing = None

    def blocked(cues):
        calls.append(cues)
        assert release.wait(timeout=10)
        raise ValueError("late read failure")

    try:
        monkeypatch.setattr(memories.coordinator("slow"), "recall", blocked)
        result = await memories.recall(timeout=1)
        assert result["slow"].status == "unavailable"
        assert result["slow"].error == "TimeoutError"
        assert result["empty"].status == "no_match"
        retries = await asyncio.gather(
            *(memories.recall(timeout=0.25) for _ in range(3))
        )
        assert all(r["slow"].status == "unavailable" for r in retries)
        assert all(r["empty"].status == "no_match" for r in retries)
        assert len(calls) == 1

        closing = asyncio.create_task(memories.close())
        async with asyncio.timeout(5):
            while stores["body:empty"].writer is not None:
                await asyncio.sleep(0.01)
        assert not closing.done()
        assert stores["body:slow"].writer is not None
        assert (await memories.recall(["slow"]))["slow"].status == "unavailable"
    finally:
        release.set()
        if closing is not None:
            await closing
        await memories.close()
    assert stores["body:slow"].writer is None


async def test_cancelled_search_keeps_its_slot_until_the_worker_finishes(
    stores, monkeypatch
):
    memories = await BodyMemories.start(None, "db", ["A"])
    started = asyncio.Event()
    loop = asyncio.get_running_loop()
    release = Event()
    calls = []

    def read(cues):
        calls.append(cues)
        if len(calls) == 1:
            loop.call_soon_threadsafe(started.set)
            assert release.wait(timeout=10)
            raise ValueError("abandoned search")
        return ()

    try:
        monkeypatch.setattr(memories.coordinator("A"), "recall", read)
        first = asyncio.create_task(memories.recall())
        await asyncio.wait_for(started.wait(), timeout=5)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert (await memories.recall(timeout=0.1))["A"].error == "TimeoutError"
        assert len(calls) == 1
        release.set()
        assert (await memories.recall(sensor="imu", timeout=5))[
            "A"
        ].status == "no_match"
        assert len(calls) == 2
    finally:
        release.set()
        await memories.close()
