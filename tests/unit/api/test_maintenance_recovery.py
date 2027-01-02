"""A cold vector store must leave graph jobs registered and retryable."""

import asyncio
from unittest.mock import Mock

import pytest

from sophia.api.app import _build_maintenance_handlers
from sophia.ingestion.graph_startup import GraphNotReady
from sophia.maintenance.config import MaintenanceConfig
from sophia.maintenance.job_queue import MaintenanceJob, MaintenanceQueue
from sophia.maintenance.scheduler import MaintenanceScheduler


def test_default_rollup_runs_without_vector_store_or_hermes():
    graph = Mock()
    graph._execute_read.return_value = []
    connect = Mock(side_effect=AssertionError("vector store unavailable"))
    handlers = _build_maintenance_handlers(
        MaintenanceConfig(), graph, connect, None, "http://hermes"
    )
    handlers["type_rollup"]()
    connect.assert_not_called()
    # No continuing owner exists. Keep deferred proposal reports pending.
    handlers["relationship_discovery"]()
    graph._execute_read.assert_not_called()
    graph.get_all_type_definitions.assert_not_called()
    graph.list_all_edges.assert_not_called()
    graph.add_edge.assert_not_called()


@pytest.mark.asyncio
async def test_maintenance_recovers_after_vector_startup_failure(monkeypatch):
    # Proposals and vector maintenance use the same connection resolver.
    vector_client = object()
    connect = Mock(
        side_effect=[ConnectionError("still offline"), vector_client, vector_client]
    )
    correct, emerge, rollup = Mock(), Mock(), Mock()
    monkeypatch.setattr(
        "sophia.maintenance.type_correction_handler.build_type_correction_handler",
        Mock(return_value=correct),
    )
    emergence = Mock(return_value=emerge)
    monkeypatch.setattr(
        "sophia.maintenance.emergence_handler.build_emergence_handler", emergence
    )
    rollups = Mock(return_value=rollup)
    monkeypatch.setattr(
        "sophia.maintenance.type_rollup_handler.build_type_rollup_handler", rollups
    )

    graph = Mock()
    graph._execute_read.return_value = []
    config = MaintenanceConfig(enabled=False, rollup_sim_threshold=0.7)
    queue = Mock(spec=MaintenanceQueue)
    handlers = _build_maintenance_handlers(
        config, graph, connect, None, "http://hermes"
    )
    scheduler = MaintenanceScheduler(
        queue=queue,
        event_bus=Mock(),
        config=config,
        handlers=handlers,
        hcg_client=graph,
    )
    correction = MaintenanceJob("a", "type_correction", "low", {}, "now")
    emergence_job = MaintenanceJob(
        "b", "type_emergence", "normal", {"type_uuid": "owl"}, "now"
    )
    rollup_job = MaintenanceJob("c", "type_rollup", "low", {}, "now")
    await scheduler._dispatch_job(correction)
    correct.assert_called_once_with()
    connect.assert_not_called()
    await scheduler._dispatch_job(emergence_job)
    queue.requeue.assert_called_once_with(emergence_job)
    emerge.assert_not_called()

    await scheduler._dispatch_job(emergence_job)
    await scheduler._dispatch_job(rollup_job)
    queue.requeue.assert_called_once()
    assert emergence.call_args.kwargs["milvus"] is vector_client
    assert rollups.call_args.kwargs["milvus"] is vector_client
    emerge.assert_called_once_with("owl")
    rollup.assert_called_once_with()


@pytest.mark.asyncio
async def test_only_vector_work_waits_for_the_shared_graph(monkeypatch):
    ready = asyncio.Event()
    vector_client = object()

    def resolve():
        if not ready.is_set():
            raise GraphNotReady(ready)
        return vector_client

    correct, emerge, rollup = Mock(), Mock(), Mock()
    monkeypatch.setattr(
        "sophia.maintenance.type_correction_handler.build_type_correction_handler",
        Mock(return_value=correct),
    )
    monkeypatch.setattr(
        "sophia.maintenance.emergence_handler.build_emergence_handler",
        Mock(return_value=emerge),
    )
    monkeypatch.setattr(
        "sophia.maintenance.type_rollup_handler.build_type_rollup_handler",
        Mock(return_value=rollup),
    )
    config = MaintenanceConfig(enabled=False, rollup_sim_threshold=0.7)
    queue = Mock(spec=MaintenanceQueue)
    graph = Mock()
    graph._execute_read.return_value = []
    inspection = Mock()
    scheduler = MaintenanceScheduler(
        queue,
        Mock(),
        config,
        _build_maintenance_handlers(config, graph, resolve, None, "http://hermes"),
        inspection=inspection,
    )
    waiting = [
        MaintenanceJob(
            "a", "type_emergence", "normal", {"type_uuid": "owl"}, "then", 2
        ),
        MaintenanceJob("b", "type_rollup", "low", {}, "then"),
    ]
    for job in waiting:
        await scheduler._dispatch_job(job)
    await scheduler._dispatch_job(
        MaintenanceJob("c", "type_correction", "low", {}, "then")
    )
    correct.assert_called_once_with()
    emerge.assert_not_called()
    rollup.assert_not_called()
    assert [call.args[0] for call in queue.defer.call_args_list] == waiting
    events = [call.args[1] for call in inspection.record.call_args_list]
    assert events.count("deferred") == 2
    assert "handler_failed" not in events
    ready.set()
    for job in waiting:
        await scheduler._dispatch_job(job)
    emerge.assert_called_once_with("owl")
    rollup.assert_called_once_with()
    queue.requeue.assert_not_called()
    assert [job.attempts for job in waiting] == [2, 0]
