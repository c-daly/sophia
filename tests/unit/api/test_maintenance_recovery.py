"""A cold vector store must leave graph jobs registered and retryable."""

from unittest.mock import Mock

import pytest

from sophia.api.app import _build_maintenance_handlers
from sophia.maintenance.config import MaintenanceConfig
from sophia.maintenance.job_queue import MaintenanceJob, MaintenanceQueue
from sophia.maintenance.scheduler import MaintenanceScheduler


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
    config = MaintenanceConfig(enabled=False)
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
