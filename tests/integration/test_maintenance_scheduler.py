"""Integration test for MaintenanceScheduler with real Redis.

Requires: Redis running on localhost:6379.

Uses a dedicated Redis DB (15 by default, override with SOPHIA_TEST_REDIS_URL)
so the test queue is isolated from a live Sophia instance: its maintenance
dispatch loop runs on db 0 and would otherwise brpop the jobs these tests
enqueue out from under them, making pending_count assertions flaky.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from unittest.mock import MagicMock

import pytest
import redis as redis_lib
from logos_config import RedisConfig
from logos_events import EventBus

from sophia.ingestion.graph_startup import GraphServices, GraphStartup
from sophia.maintenance.config import MaintenanceConfig
from sophia.maintenance.job_queue import MaintenanceQueue, PRIORITY_ORDER
from sophia.maintenance.scheduler import MaintenanceScheduler

# Dedicated test DB so a running Sophia (which uses db 0) cannot drain the
# queue mid-test; override with SOPHIA_TEST_REDIS_URL if db 15 is taken.
TEST_REDIS_URL = os.environ.get("SOPHIA_TEST_REDIS_URL", "redis://localhost:6379/15")

REDIS_AVAILABLE = False
try:
    _r = redis_lib.from_url(TEST_REDIS_URL)
    _r.ping()
    REDIS_AVAILABLE = True
    _r.close()
except Exception:
    pass

pytestmark = pytest.mark.skipif(not REDIS_AVAILABLE, reason="Redis not available")


class TestMaintenanceSchedulerIntegration:
    """Integration tests for MaintenanceScheduler against real Redis."""

    def setup_method(self) -> None:
        self.redis = redis_lib.from_url(TEST_REDIS_URL)
        # Clean up all priority queue keys and failed key before each test
        for key in PRIORITY_ORDER:
            self.redis.delete(key)
        self.redis.delete("sophia:maintenance:failed")

    def teardown_method(self) -> None:
        for key in PRIORITY_ORDER:
            self.redis.delete(key)
        self.redis.delete("sophia:maintenance:failed")
        self.redis.close()

    def _make_mock_event_bus(self) -> MagicMock:
        """Create a mock EventBus that records subscriptions."""
        bus = MagicMock()
        bus.subscribe = MagicMock()
        bus.listen = MagicMock()
        bus.stop = MagicMock()
        bus.close = MagicMock()
        return bus

    def test_proposal_processed_enqueues_relationship_discovery(self) -> None:
        """_on_proposal_processed enqueues relationship_discovery job."""
        queue = MaintenanceQueue(self.redis)
        event_bus = self._make_mock_event_bus()
        handler_called: list[dict] = []

        def mock_handler(**kwargs: object) -> None:
            handler_called.append(kwargs)

        config = MaintenanceConfig(
            periodic_enabled=False,
            event_driven_enabled=False,
            threshold_enabled=False,
        )

        scheduler = MaintenanceScheduler(
            queue=queue,
            event_bus=event_bus,
            config=config,
            handlers={"relationship_discovery": mock_handler},
        )

        # Simulate the event that the EventBus would deliver
        scheduler._on_proposal_processed(
            {
                "event_type": "proposal_processed",
                "source": "sophia",
                "payload": {
                    "affected_node_uuids": ["n1", "n2"],
                    "new_types": [],
                    "updated_types": [],
                },
            }
        )

        # Verify job was enqueued into real Redis
        assert queue.pending_count() == 1

        # Dequeue and verify contents
        job = queue.dequeue(timeout=1)
        assert job is not None
        assert job.job_type == "relationship_discovery"
        assert job.params == {"node_uuids": ["n1", "n2"]}

    def test_proposal_processed_enqueues_type_emergence(self) -> None:
        """_on_proposal_processed enqueues type_emergence for updated type UUIDs."""
        queue = MaintenanceQueue(self.redis)
        event_bus = self._make_mock_event_bus()

        config = MaintenanceConfig(
            periodic_enabled=False,
            event_driven_enabled=False,
            threshold_enabled=False,
        )

        scheduler = MaintenanceScheduler(
            queue=queue,
            event_bus=event_bus,
            config=config,
            handlers={
                "relationship_discovery": lambda **kw: None,
                "type_emergence": lambda **kw: None,
            },
        )

        scheduler._on_proposal_processed(
            {
                "event_type": "proposal_processed",
                "source": "sophia",
                "payload": {
                    "affected_node_uuids": ["n1"],
                    "new_types": [],
                    "updated_types": [
                        {"uuid": "type_Vehicle", "name": "Vehicle"},
                        {"uuid": "type_Tool", "name": "Tool"},
                    ],
                },
            }
        )

        # 1 relationship_discovery + 2 type_emergence = 3 jobs
        assert queue.pending_count() == 3

    def test_threshold_crossed_enqueues_high_priority(self) -> None:
        """_on_threshold_crossed enqueues with high priority."""
        queue = MaintenanceQueue(self.redis)
        event_bus = self._make_mock_event_bus()

        config = MaintenanceConfig(
            periodic_enabled=False,
            post_ingestion_enabled=False,
            threshold_enabled=False,
        )

        scheduler = MaintenanceScheduler(
            queue=queue,
            event_bus=event_bus,
            config=config,
            handlers={"consolidation": lambda **kw: None},
        )

        scheduler._on_threshold_crossed(
            {
                "event_type": "threshold_crossed",
                "payload": {
                    "job_type": "consolidation",
                    "params": {"type_uuid": "type_Animal"},
                },
            }
        )

        assert queue.pending_count() == 1
        job = queue.dequeue(timeout=1)
        assert job is not None
        assert job.priority == "high"
        assert job.params == {"type_uuid": "type_Animal"}

    @pytest.mark.asyncio
    async def test_dispatch_loop_processes_jobs(self) -> None:
        """Dispatch loop dequeues and processes jobs from real Redis."""
        queue = MaintenanceQueue(self.redis)
        event_bus = self._make_mock_event_bus()
        results: list[dict] = []
        job_processed = asyncio.Event()

        def mock_handler(**kwargs: object) -> None:
            results.append(kwargs)
            job_processed.set()

        config = MaintenanceConfig(
            periodic_enabled=False,
            event_driven_enabled=False,
            post_ingestion_enabled=False,
        )

        scheduler = MaintenanceScheduler(
            queue=queue,
            event_bus=event_bus,
            config=config,
            handlers={"type_emergence": mock_handler},
        )

        # Enqueue a job directly into Redis
        queue.enqueue("type_emergence", params={"type_uuid": "t1"})

        # Start the dispatch loop briefly
        scheduler._running = True
        scheduler._semaphore = asyncio.Semaphore(2)
        task = asyncio.create_task(scheduler._dispatch_loop())

        # Wait for the job to be processed (with timeout fallback)
        try:
            await asyncio.wait_for(job_processed.wait(), timeout=5)
        except asyncio.TimeoutError:
            pass

        scheduler._running = False
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

        assert len(results) == 1
        assert results[0] == {"type_uuid": "t1"}

    @pytest.mark.asyncio
    async def test_dispatch_loop_handles_unknown_job_type(self) -> None:
        """Dispatch loop skips jobs with no registered handler."""
        queue = MaintenanceQueue(self.redis)
        event_bus = self._make_mock_event_bus()
        job_seen = asyncio.Event()

        # Patch _dispatch_job to signal when a job has been seen
        original_dispatch = MaintenanceScheduler._dispatch_job

        async def signaling_dispatch(self_inner, job):  # type: ignore[no-untyped-def]
            await original_dispatch(self_inner, job)
            job_seen.set()

        config = MaintenanceConfig(
            periodic_enabled=False,
            event_driven_enabled=False,
            post_ingestion_enabled=False,
        )

        scheduler = MaintenanceScheduler(
            queue=queue,
            event_bus=event_bus,
            config=config,
            handlers={},  # No handlers registered
        )

        # Monkey-patch to detect when the job is dispatched
        scheduler._dispatch_job = lambda job: signaling_dispatch(scheduler, job)  # type: ignore[assignment]

        queue.enqueue("unknown_job", params={"x": 1})

        scheduler._running = True
        scheduler._semaphore = asyncio.Semaphore(2)
        task = asyncio.create_task(scheduler._dispatch_loop())

        # Wait for the job to be seen (with timeout fallback)
        try:
            await asyncio.wait_for(job_seen.wait(), timeout=5)
        except asyncio.TimeoutError:
            pass

        scheduler._running = False
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

        # Job was consumed (dequeued) but not re-enqueued
        assert queue.pending_count() == 0

    def test_requeue_and_fail_after_max_retries(self) -> None:
        """Jobs that fail repeatedly end up in the failed queue."""
        queue = MaintenanceQueue(self.redis)

        queue.enqueue("test_job", params={"key": "val"})
        job = queue.dequeue(timeout=1)
        assert job is not None

        # Requeue up to MAX_RETRIES
        for _ in range(MaintenanceQueue.MAX_RETRIES):
            queue.requeue(job)

        # After MAX_RETRIES requeues, job should be in failed queue
        failed_count: int = self.redis.llen("sophia:maintenance:failed")
        assert failed_count == 1

        # Pending queue should have the intermediate requeues minus the final one
        # (MAX_RETRIES - 1 requeues went to pending, last one went to failed)
        pending_count = queue.pending_count()
        assert pending_count == MaintenanceQueue.MAX_RETRIES - 1

    def test_priority_ordering(self) -> None:
        """Jobs are dequeued in priority order: high, normal, low."""
        queue = MaintenanceQueue(self.redis)

        # Enqueue in reverse priority order
        queue.enqueue("low_job", priority="low", params={"p": "low"})
        queue.enqueue("normal_job", priority="normal", params={"p": "normal"})
        queue.enqueue("high_job", priority="high", params={"p": "high"})

        assert queue.pending_count() == 3

        # Dequeue should return high first, then normal, then low
        job1 = queue.dequeue(timeout=1)
        assert job1 is not None
        assert job1.priority == "high"

        job2 = queue.dequeue(timeout=1)
        assert job2 is not None
        assert job2.priority == "normal"

        job3 = queue.dequeue(timeout=1)
        assert job3 is not None
        assert job3.priority == "low"

        assert queue.pending_count() == 0

    @pytest.mark.asyncio
    @pytest.mark.parametrize("restart", [False, True])
    async def test_graph_wait_survives_shutdown_without_spending_retries(
        self, restart: bool
    ) -> None:
        release = threading.Event()
        client = MagicMock()

        def initialize():
            assert release.wait(12)
            return GraphServices(client, MagicMock())

        graph = GraphStartup(initialize)
        done = asyncio.Event()
        corrected = asyncio.Event()
        completed: list[str] = []

        async def vector_work(case: str) -> None:
            assert graph.require().milvus is client
            completed.append(case)
            if len(completed) == 2:
                done.set()

        async def correction() -> None:
            corrected.set()

        def consumer():
            queue = MaintenanceQueue(
                self.redis, graph_ready=lambda: graph.phase == "ready"
            )
            scheduler = MaintenanceScheduler(
                queue,
                self._make_mock_event_bus(),
                MaintenanceConfig(
                    periodic_enabled=False, rollup_enabled=False, max_concurrent_jobs=1
                ),
                {"vector": vector_work, "correction": correction},
            )
            return queue, scheduler

        queue, scheduler = consumer()
        older = queue.enqueue("vector", "low", {"case": "older"})
        job = queue.dequeue(0)
        assert job is not None
        job.attempts = 1
        queue.requeue(job)  # One genuine failure left before the retry limit.
        high = queue.enqueue("vector", "high", {"case": "urgent"})
        queue.enqueue("correction", "low")
        start = asyncio.create_task(scheduler.start())
        try:
            # One worker. Reaching correction proves the blocked handlers
            # released the slot even though the initializer is still waiting.
            await asyncio.wait_for(corrected.wait(), 3)
            assert not completed
            if restart:
                await asyncio.wait_for(scheduler.stop(), 3)
                await start
                queue, scheduler = consumer()
                start = asyncio.create_task(scheduler.start())
            assert queue.pending_count() == 2
            assert queue.dequeue(0) is None
            retained = {
                row["id"]: row["attempts"]
                for key in PRIORITY_ORDER
                for row in map(json.loads, self.redis.lrange(key, 0, -1))
            }
            assert retained == {older: 2, high: 0}
            release.set()
            await asyncio.wait_for(done.wait(), 4)
        finally:
            release.set()
            await asyncio.wait_for(scheduler.stop(), 3)
            await start
            await graph.close()
        assert completed == ["urgent", "older"]
        assert queue.pending_count() == 0
        assert self.redis.llen(queue.FAILED_KEY) == 0

    @pytest.mark.parametrize("mode", ["idle", "delayed-listener", "pending"])
    def test_shutdown_is_bounded_in_external_process(self, mode: str) -> None:
        """A blocking Redis call can defeat any in-loop asyncio deadline."""
        source = Path(__file__).resolve().parents[2] / "src"
        environment = dict(os.environ)
        environment["PYTHONPATH"] = os.pathsep.join(
            (str(source), environment.get("PYTHONPATH", ""))
        )
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), mode],
            env=environment,
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert result.returncode == 0, result.stdout + result.stderr


async def _exercise_shutdown(mode: str) -> None:
    """Actual Redis and EventBus, with controlled independent handler effects."""
    redis = redis_lib.from_url(TEST_REDIS_URL, decode_responses=True)
    connection = redis.connection_pool.connection_kwargs
    config = RedisConfig(
        host=connection["host"],
        port=connection["port"],
        db=connection.get("db", 0),
        password=connection.get("password"),
    )
    queue = MaintenanceQueue(redis)
    bus = EventBus(config)
    invoked: list[str] = []
    effects: list[str] = []
    entered = asyncio.Event()
    release = asyncio.Event()
    callback_entered = threading.Event()

    async def handler(case: str) -> None:
        invoked.append(case)
        if case == "inflight":
            entered.set()
            await release.wait()
        if case == "retry":
            raise RuntimeError("controlled retry")
        if case == "high-first":
            queue.enqueue("work", "high", {"case": "late"})
        effects.append(case)

    def delayed_callback(event: dict) -> None:
        callback_entered.set()
        # The listener join outlasts the dispatch loop's one-second BRPOP.
        time.sleep(2.5)

    async def until(predicate, timeout=4):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            await asyncio.sleep(0.02)
        raise AssertionError("shutdown probe never reached its expected state")

    def blocked() -> bool:
        return any(
            client["cmd"] == "brpop"
            and "b" in client["flags"]
            and str(client["db"]) == str(config.db)
            for client in redis.client_list()
        )

    scheduler = MaintenanceScheduler(
        queue,
        bus,
        MaintenanceConfig(
            periodic_enabled=False, rollup_enabled=False, max_concurrent_jobs=1
        ),
        {"work": handler},
    )
    if mode == "delayed-listener":
        bus.subscribe("logos:test:maintenance-stop", delayed_callback)
    queue.enqueue(
        "work", params={"case": "inflight" if mode == "pending" else "before"}
    )
    start = asyncio.create_task(scheduler.start())
    try:
        if mode == "pending":
            await asyncio.wait_for(entered.wait(), 4)
        else:
            await until(lambda: effects == ["before"])
        await until(blocked)
        if mode == "delayed-listener":
            publisher = EventBus(config)
            try:
                publisher.publish("logos:test:maintenance-stop", {"source": "test"})
                await until(callback_entered.is_set)
            finally:
                publisher.close()
        stop = asyncio.create_task(scheduler.stop())
        if mode == "pending":
            # The acquired handler is still in progress. Admit a pending batch
            # after the final normal pop, before permitting the handler to end.
            await until(
                lambda: scheduler._dispatch_task is not None
                and scheduler._dispatch_task.done()
            )
            assert not stop.done()
            for case, priority in (
                ("low", "low"),
                ("normal", "normal"),
                ("high-first", "high"),
                ("retry", "high"),
            ):
                queue.enqueue("work", priority, {"case": case})
            release.set()
        await stop
        # The API cancels the scheduler task after draining, so retain that
        # exact lifecycle ordering for both the idle and delayed cases.
        start.cancel()
        try:
            await start
        except asyncio.CancelledError:
            pass
        assert not scheduler._job_tasks
        if mode == "pending":
            assert invoked == ["inflight", "high-first", "retry", "normal", "low"]
            assert effects == ["inflight", "high-first", "normal", "low"]
            remaining = [
                json.loads(value)
                for value in redis.lrange(MaintenanceQueue.QUEUE_KEY_HIGH, 0, -1)
            ]
            assert {
                value["params"]["case"]: value["attempts"] for value in remaining
            } == {
                "late": 0,
                "retry": 1,
            }
            assert queue.pending_count() == 2
            late = queue.dequeue(timeout=0)
            retry = queue.dequeue(timeout=0)
            assert late is not None and late.params == {"case": "late"}
            assert retry is not None and retry.params == {"case": "retry"}
        else:
            assert invoked == effects == ["before"]
        assert queue.pending_count() == 0
        assert queue.dequeue(timeout=0) is None
        assert redis.llen(MaintenanceQueue.FAILED_KEY) == 0
    finally:
        release.set()
        bus.close(timeout=0.0)
        redis.close()


if __name__ == "__main__":
    asyncio.run(_exercise_shutdown(sys.argv[1]))
