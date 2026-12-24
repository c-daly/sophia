"""Report continuing experiential readiness through the existing health schema."""

import importlib
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("memory_available", [None, False, True])
def test_health_reports_experiential_memory_readiness(monkeypatch, memory_available):
    api = importlib.import_module("sophia.api.app")
    hcg = MagicMock()
    hcg.health_check.return_value = {"neo4j": True, "milvus": True}
    monkeypatch.setattr(api, "_hcg_client", hcg)
    app = api.create_app()
    if memory_available is not None:
        app.state.experience_coordinator = SimpleNamespace(available=memory_available)

    response = TestClient(app).get("/health")
    assert response.status_code == 200
    result = response.json()
    ready = memory_available is True
    assert result["status"] == ("healthy" if ready else "degraded")
    dependency = result["dependencies"]["experiential_memory"]
    assert dependency["status"] == ("healthy" if ready else "unavailable")
    assert dependency["connected"] == ready
