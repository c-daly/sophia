"""Startup owns attempts independently of HTTP, proposals and the scheduler."""

import asyncio
import threading
from unittest.mock import MagicMock

import pytest

from sophia.ingestion import graph_startup
from sophia.ingestion.graph_startup import GraphNotReady, GraphServices, GraphStartup

pytestmark = [pytest.mark.asyncio, pytest.mark.unit]


async def test_shared_setup_recovers_without_request_traffic(monkeypatch):
    now = 10.0
    monkeypatch.setattr(graph_startup, "monotonic", lambda: now)
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    services = GraphServices(MagicMock(), MagicMock())

    def connect():
        loop.call_soon_threadsafe(started.set)
        assert release.wait(4)
        return services

    setup = MagicMock(side_effect=[ConnectionError(), connect])
    graph = GraphStartup(lambda: setup()())
    try:
        assert graph.phase == "warming_up"
        await asyncio.wait_for(started.wait(), timeout=3)
        now += 61
        assert graph.phase == "unavailable"
        with pytest.raises(GraphNotReady) as waiting:
            graph.require()

        def blocked():
            with pytest.raises(GraphNotReady):
                graph.require()

        async with asyncio.timeout(1):
            await asyncio.gather(*(asyncio.to_thread(blocked) for _ in range(8)))
        assert setup.call_count == 2
        release.set()
        await asyncio.wait_for(waiting.value.ready.wait(), timeout=2)
        assert graph.phase == "ready"
        assert graph.require() is services
        assert setup.call_count == 2
    finally:
        release.set()
        await graph.close()
    services.milvus.disconnect.assert_called_once()
    with pytest.raises(GraphNotReady):
        graph.require()


@pytest.mark.parametrize("succeed", [True, False])
async def test_shutdown_during_setup_never_publishes_a_late_result(succeed):
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    services = GraphServices(MagicMock(), MagicMock())

    def connect():
        loop.call_soon_threadsafe(started.set)
        assert release.wait(3)
        if not succeed:
            raise ConnectionError("offline")
        return services

    initialize = MagicMock(side_effect=connect)
    graph = GraphStartup(initialize)
    await asyncio.wait_for(started.wait(), timeout=2)
    closing = asyncio.create_task(graph.close())
    await asyncio.sleep(0)
    release.set()
    await asyncio.wait_for(closing, timeout=0.8)
    assert graph.phase == "unavailable"
    assert initialize.call_count == 1
    assert services.milvus.disconnect.call_count == int(succeed)


async def test_shutdown_interrupts_retry_delay():
    failed = asyncio.Event()
    loop = asyncio.get_running_loop()

    def offline():
        loop.call_soon_threadsafe(failed.set)
        raise ConnectionError("offline")

    initialize = MagicMock(side_effect=offline)
    graph = GraphStartup(initialize)
    await asyncio.wait_for(failed.wait(), timeout=2)
    await asyncio.wait_for(graph.close(), timeout=0.5)
    initialize.assert_called_once()
