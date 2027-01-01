"""Tests for MaintenanceScheduler core."""

from __future__ import annotations

import asyncio
import threading
from unittest.mock import MagicMock, patch

import pytest

from sophia.operational_inspection import OperationalInspectionRecorder
from sophia.maintenance.config import MaintenanceConfig
from sophia.maintenance.emergence_handler import ONTOLOGY_CHANGED_CHANNEL
from sophia.maintenance.job_queue import MaintenanceJob, MaintenanceQueue
from sophia.maintenance.scheduler import MaintenanceScheduler


def _make_job(job_type: str = "consolidation", **kwargs) -> MaintenanceJob:
    """Create a MaintenanceJob for testing."""
    defaults = {
        "id": "maint-test123",
        "job_type": job_type,
        "priority": "normal",
        "params": {},
        "created_at": "2026-03-04T00:00:00+00:00",
        "attempts": 0,
    }
    defaults.update(kwargs)
    return MaintenanceJob(**defaults)


@pytest.mark.asyncio
async def test_confidence_repair_runs_on_next_period_and_cannot_block_other_jobs():
    client = MagicMock()
    client.get_all_type_definitions.return_value = []
    client.repair_confidence.side_effect = RuntimeError("repair unavailable")
    scheduler = MaintenanceScheduler(
        queue=MagicMock(spec=MaintenanceQueue),
        event_bus=MagicMock(),
        config=MaintenanceConfig(periodic_interval_seconds=37),
        handlers={"type_emergence": MagicMock()},
        hcg_client=client,
    )
    scheduler._running = True

    async def advance(seconds):
        assert seconds == 37
        # The API already requested a startup pass. The first scheduler scan
        # should therefore do only its other work.
        if client.get_all_type_definitions.call_count == 1:
            client.repair_confidence.assert_not_called()
        else:
            scheduler._running = False

    with patch("sophia.maintenance.scheduler.asyncio.sleep", advance):
        await scheduler._periodic_loop()
    client.repair_confidence.assert_called_once_with()
    assert client.get_all_type_definitions.call_count == 2


class TestMaintenanceSchedulerInit:
    """Tests for scheduler initialization and subscription setup."""

    def setup_method(self) -> None:
        self.mock_queue = MagicMock(spec=MaintenanceQueue)
        self.mock_event_bus = MagicMock()
        self.handlers = {"consolidation": MagicMock(), "pruning": MagicMock()}

    def test_init_registers_handlers(self) -> None:
        """Scheduler should store handlers dict and wire up config."""
        config = MaintenanceConfig(enabled=True)
        scheduler = MaintenanceScheduler(
            queue=self.mock_queue,
            event_bus=self.mock_event_bus,
            config=config,
            handlers=self.handlers,
        )
        assert scheduler._handlers == self.handlers
        assert scheduler._config is config
        assert scheduler._queue is self.mock_queue

    def test_disabled_scheduler_does_nothing(self) -> None:
        """When enabled=False, no EventBus subscriptions should be created."""
        config = MaintenanceConfig(enabled=False)
        MaintenanceScheduler(
            queue=self.mock_queue,
            event_bus=self.mock_event_bus,
            config=config,
            handlers=self.handlers,
        )
        self.mock_event_bus.subscribe.assert_not_called()

    def test_enabled_scheduler_subscribes_to_proposal_processed(self) -> None:
        """When post_ingestion_enabled, should subscribe to proposal_processed."""
        config = MaintenanceConfig(
            enabled=True,
            post_ingestion_enabled=True,
            event_driven_enabled=False,
        )
        MaintenanceScheduler(
            queue=self.mock_queue,
            event_bus=self.mock_event_bus,
            config=config,
            handlers=self.handlers,
        )
        subscribe_calls = self.mock_event_bus.subscribe.call_args_list
        channels = [c[0][0] for c in subscribe_calls]
        assert "logos:sophia:proposal_processed" in channels

    def test_disabled_post_ingestion_skips_subscription(self) -> None:
        """When post_ingestion_enabled=False, should not subscribe to proposal_processed."""
        config = MaintenanceConfig(
            enabled=True,
            post_ingestion_enabled=False,
            event_driven_enabled=False,
        )
        MaintenanceScheduler(
            queue=self.mock_queue,
            event_bus=self.mock_event_bus,
            config=config,
            handlers=self.handlers,
        )
        subscribe_calls = self.mock_event_bus.subscribe.call_args_list
        channels = [c[0][0] for c in subscribe_calls]
        assert "logos:sophia:proposal_processed" not in channels

    def test_event_driven_enabled_subscribes_threshold(self) -> None:
        """When event_driven_enabled, should subscribe to threshold_crossed."""
        config = MaintenanceConfig(
            enabled=True,
            post_ingestion_enabled=False,
            event_driven_enabled=True,
        )
        MaintenanceScheduler(
            queue=self.mock_queue,
            event_bus=self.mock_event_bus,
            config=config,
            handlers=self.handlers,
        )
        subscribe_calls = self.mock_event_bus.subscribe.call_args_list
        channels = [c[0][0] for c in subscribe_calls]
        assert "logos:sophia:threshold_crossed" in channels

    def test_subscribes_to_ontology_type_created_when_redis_present(self) -> None:
        """With a Redis handle, subscribe to ontology.type_created for sync."""
        config = MaintenanceConfig(enabled=True)
        MaintenanceScheduler(
            queue=self.mock_queue,
            event_bus=self.mock_event_bus,
            config=config,
            handlers=self.handlers,
            redis_client=MagicMock(),
        )
        subscribe_calls = self.mock_event_bus.subscribe.call_args_list
        channels = [c[0][0] for c in subscribe_calls]
        assert ONTOLOGY_CHANGED_CHANNEL in channels

    def test_no_ontology_subscription_without_redis(self) -> None:
        """Without a Redis handle, the snapshot-sync subscription is skipped."""
        config = MaintenanceConfig(enabled=True)
        MaintenanceScheduler(
            queue=self.mock_queue,
            event_bus=self.mock_event_bus,
            config=config,
            handlers=self.handlers,
        )
        subscribe_calls = self.mock_event_bus.subscribe.call_args_list
        channels = [c[0][0] for c in subscribe_calls]
        assert ONTOLOGY_CHANGED_CHANNEL not in channels


class TestEventHandlers:
    """Tests for event handler methods that enqueue jobs."""

    def setup_method(self) -> None:
        self.mock_queue = MagicMock(spec=MaintenanceQueue)
        self.mock_event_bus = MagicMock()
        self.handlers = {
            "relationship_discovery": MagicMock(),
            "type_emergence": MagicMock(),
            "consolidation": MagicMock(),
        }
        config = MaintenanceConfig(enabled=True)
        self.scheduler = MaintenanceScheduler(
            queue=self.mock_queue,
            event_bus=self.mock_event_bus,
            config=config,
            handlers=self.handlers,
        )

    def test_on_proposal_processed_enqueues_jobs(self) -> None:
        """_on_proposal_processed should enqueue relationship_discovery and type_emergence."""
        event = {
            "event_type": "proposal_processed",
            "source": "sophia",
            "payload": {
                "affected_node_uuids": ["node-1", "node-2"],
                "new_types": [],
                "updated_types": [
                    {"uuid": "type_Person", "name": "Person"},
                    {"uuid": "type_Organization", "name": "Organization"},
                ],
            },
        }
        self.scheduler._on_proposal_processed(event)

        enqueue_calls = self.mock_queue.enqueue.call_args_list
        job_types = [c[1]["job_type"] for c in enqueue_calls]
        assert "relationship_discovery" in job_types
        assert "type_emergence" in job_types

    def test_on_threshold_crossed_enqueues_event_job(self) -> None:
        """_on_threshold_crossed should enqueue job type from event payload."""
        event = {
            "event_type": "threshold_crossed",
            "payload": {
                "job_type": "consolidation",
                "params": {"threshold": 0.9},
            },
        }
        self.scheduler._on_threshold_crossed(event)

        self.mock_queue.enqueue.assert_called_once_with(
            job_type="consolidation",
            priority="high",
            params={"threshold": 0.9},
        )

    def test_on_proposal_processed_calls_check_thresholds(self) -> None:
        """_on_proposal_processed should call _check_thresholds for new/updated types."""
        config = MaintenanceConfig(enabled=True, threshold_enabled=True)
        scheduler = MaintenanceScheduler(
            queue=self.mock_queue,
            event_bus=MagicMock(),
            config=config,
            handlers=self.handlers,
            hcg_client=MagicMock(),
        )
        event = {
            "event_type": "proposal_processed",
            "payload": {
                "affected_node_uuids": [],
                "new_types": [{"uuid": "type_vehicle", "name": "vehicle"}],
                "updated_types": [{"uuid": "type_person", "name": "person"}],
            },
        }
        # _check_thresholds logs and returns, so just verify no error
        scheduler._on_proposal_processed(event)


class TestDispatch:
    """Tests for async job dispatch."""

    def setup_method(self) -> None:
        self.mock_queue = MagicMock(spec=MaintenanceQueue)
        self.mock_event_bus = MagicMock()
        self.mock_handler = MagicMock(return_value={"status": "ok"})
        self.handlers = {"consolidation": self.mock_handler}
        config = MaintenanceConfig(enabled=True)
        self.scheduler = MaintenanceScheduler(
            queue=self.mock_queue,
            event_bus=self.mock_event_bus,
            config=config,
            handlers=self.handlers,
        )

    @pytest.mark.asyncio
    async def test_dispatch_calls_handler(self) -> None:
        """_dispatch_job should call the correct handler with job.params."""
        job = _make_job("consolidation", params={"key": "value"})
        await self.scheduler._dispatch_job(job)
        self.mock_handler.assert_called_once_with(key="value")

    @pytest.mark.asyncio
    async def test_dispatch_unknown_job_type_logs_warning(self) -> None:
        """_dispatch_job with unknown type should log a warning, not raise."""
        job = _make_job("unknown_type")
        with patch("sophia.maintenance.scheduler.logger") as mock_logger:
            await self.scheduler._dispatch_job(job)
        mock_logger.warning.assert_called_once()
        call_args = mock_logger.warning.call_args
        assert "unknown_type" in str(call_args)

    @pytest.mark.asyncio
    async def test_dispatch_requeues_on_failure(self) -> None:
        """_dispatch_job should requeue job when handler raises."""
        self.mock_handler.side_effect = RuntimeError("boom")
        job = _make_job("consolidation")
        await self.scheduler._dispatch_job(job)
        self.mock_queue.requeue.assert_called_once_with(job)


class TestStartStop:
    """Tests for start/stop lifecycle."""

    def setup_method(self) -> None:
        self.mock_queue = MagicMock(spec=MaintenanceQueue)
        self.mock_event_bus = MagicMock()
        self.handlers = {"consolidation": MagicMock()}

    @pytest.mark.asyncio
    async def test_start_disabled_returns_immediately(self) -> None:
        """start() with enabled=False should return without running loops."""
        config = MaintenanceConfig(enabled=False)
        scheduler = MaintenanceScheduler(
            queue=self.mock_queue,
            event_bus=self.mock_event_bus,
            config=config,
            handlers=self.handlers,
        )
        await scheduler.start()
        assert not scheduler._running

    @pytest.mark.asyncio
    async def test_stop_calls_event_bus_stop(self) -> None:
        """stop() should set _running=False and call event_bus.stop()."""
        config = MaintenanceConfig(enabled=True)
        scheduler = MaintenanceScheduler(
            queue=self.mock_queue,
            event_bus=self.mock_event_bus,
            config=config,
            handlers=self.handlers,
        )
        scheduler._running = True
        await scheduler.stop()
        assert not scheduler._running
        self.mock_event_bus.stop.assert_called_once()

    @pytest.mark.asyncio
    async def test_stop_waits_for_dispatch_before_empty_drain(self) -> None:
        """The old dispatcher attempted a blocking Redis pop after stopping."""
        entered = threading.Event()
        release = threading.Event()

        def dequeue(timeout: int):
            assert timeout == 1
            entered.set()
            assert release.wait(2)
            return None

        self.mock_queue.dequeue.side_effect = dequeue
        self.mock_queue.pending_count.return_value = 0
        scheduler = MaintenanceScheduler(
            self.mock_queue,
            self.mock_event_bus,
            MaintenanceConfig(periodic_enabled=False, rollup_enabled=False),
            self.handlers,
        )
        start = asyncio.create_task(scheduler.start())
        assert await asyncio.to_thread(entered.wait, 2)
        stop = asyncio.create_task(scheduler.stop())
        await asyncio.sleep(0)
        assert not stop.done()
        self.mock_queue.pending_count.assert_not_called()
        release.set()
        await asyncio.wait_for(stop, 2)
        await asyncio.wait_for(start, 2)
        self.mock_queue.dequeue.assert_called_once_with(1)
        self.mock_queue.pending_count.assert_called_once_with()

    @pytest.mark.asyncio
    async def test_drain_limited_to_pending_batch_and_finishes_handlers(self) -> None:
        """A retry from the drain is retained for another scheduler."""
        jobs = [_make_job(id="maint-one"), _make_job(id="maint-two")]
        self.mock_queue.pending_count.return_value = len(jobs)
        self.mock_queue.dequeue.side_effect = jobs
        self.handlers["consolidation"].side_effect = RuntimeError("retry")
        scheduler = MaintenanceScheduler(
            self.mock_queue,
            self.mock_event_bus,
            MaintenanceConfig(periodic_enabled=False, rollup_enabled=False),
            self.handlers,
        )
        scheduler._running = True
        scheduler._semaphore = asyncio.Semaphore(1)
        await asyncio.wait_for(scheduler.stop(), 2)

        assert self.mock_queue.dequeue.call_count == 2
        assert all(call.args == (0,) for call in self.mock_queue.dequeue.call_args_list)
        assert [call.args[0] for call in self.mock_queue.requeue.call_args_list] == jobs
        assert not scheduler._job_tasks


@pytest.mark.asyncio
@pytest.mark.parametrize("failed", [False, True])
async def test_dispatch_inspection_only_reports_observed_handler_and_queue_results(
    failed,
):
    recorder = OperationalInspectionRecorder("life")
    queue = MagicMock(spec=MaintenanceQueue)
    handler = MagicMock(
        side_effect=RuntimeError("private-parameter") if failed else None
    )
    scheduler = MaintenanceScheduler(
        queue,
        MagicMock(),
        MaintenanceConfig(enabled=False),
        {"consolidation": handler},
        inspection=recorder,
    )
    job = _make_job("consolidation", params={"secret": "private-parameter"}, attempts=1)
    await scheduler._dispatch_job(job)
    records = recorder.snapshot().records
    assert [r.outcome for r in records] == (
        ["dispatched", "handler_failed", "requeue_returned"]
        if failed
        else ["dispatched", "handler_returned"]
    )
    for record in records:
        assert record.detail.kind == "maintenance"
        assert record.detail.job_id == job.id
        assert record.correlation.attempt == 2
        assert record.detail.duration_ms >= 0
        assert record.detail.node_ids == () and record.detail.edge_ids == ()
        assert "private-parameter" not in record.model_dump_json()
    handler.assert_called_once_with(**job.params)
    if failed:
        queue.requeue.assert_called_once_with(job)
    else:
        queue.requeue.assert_not_called()


class TestTypeSnapshotSync:
    """The ontology.type_created handler keeps the Redis snapshot in sync."""

    def setup_method(self) -> None:
        self.mock_queue = MagicMock(spec=MaintenanceQueue)
        self.mock_event_bus = MagicMock()
        self.mock_redis = MagicMock()
        self.mock_hcg = MagicMock()
        self.mock_hcg.get_all_type_definitions.return_value = [
            {"uuid": "u-engine", "name": "engine", "properties": {"member_count": 5}},
        ]
        config = MaintenanceConfig(enabled=True)
        self.scheduler = MaintenanceScheduler(
            queue=self.mock_queue,
            event_bus=self.mock_event_bus,
            config=config,
            handlers={},
            hcg_client=self.mock_hcg,
            redis_client=self.mock_redis,
        )

    def test_event_republishes_positional_snapshot(self) -> None:
        """On ontology.type_created, re-gather and write the full snapshot."""
        import json

        self.scheduler._on_ontology_type_created({"type_uuid": "u-engine"})

        self.mock_hcg.get_all_type_definitions.assert_called_once()
        self.mock_redis.set.assert_called_once()
        key, payload = self.mock_redis.set.call_args[0]
        assert key == "logos:ontology:types"
        assert json.loads(payload) == {
            "engine": {"uuid": "u-engine", "member_count": 5}
        }

    def test_event_handler_is_fail_soft(self) -> None:
        """A graph error in the handler must not propagate (listener thread)."""
        self.mock_hcg.get_all_type_definitions.side_effect = RuntimeError("boom")
        # Should not raise.
        self.scheduler._on_ontology_type_created({})
        self.mock_redis.set.assert_not_called()
