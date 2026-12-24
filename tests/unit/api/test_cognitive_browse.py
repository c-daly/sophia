"""Lifetime browse uses authenticated, scoped read-only journal aggregates."""

from unittest.mock import Mock

from fastapi.testclient import TestClient
import pytest

from sophia.api.app import create_app
from sophia.cognition.experience_store import JournalBrowseItem, JournalBrowsePage
from sophia.cognition.inspection import CognitiveInspector

pytestmark = pytest.mark.unit


def test_browse_routes_use_bound_scope_and_frozen_cursor(monkeypatch):
    monkeypatch.setenv("SOPHIA_API_TOKEN", "browse-test")
    monkeypatch.setenv("SOPHIA_MEMORY_LIFE_ID", "life")
    app = create_app()
    store = Mock()
    item = JournalBrowseItem(
        "conversation",
        "life",
        "conversation",
        {
            "through_sequence": 12,
            "occurrence_count": 3,
            "completed_count": 2,
            "first_sequence": 9,
            "last_sequence": 12,
            "conversation_count": 1,
            "request_count": 2,
            "indexed_count": 3,
            "role_counts": {"user": 2, "assistant": 1},
            "experience_kind_counts": {"observation": 2, "output": 1},
            "source_counts": {"hermes": 3},
            "association_query_count": 0,
            "association_status_counts": {},
            "graph_annotation_count": 0,
            "graph_result_count": 0,
            "graph_stored_node_count": 0,
            "graph_stored_edge_count": 0,
        },
    )
    store.inspect_browse.return_value = JournalBrowsePage(
        (item,), "conversation", 9, 12, 11, True
    )
    app.state.cognitive_inspector = CognitiveInspector(store, None)
    client = TestClient(app)
    route = "/diagnostics/cognition/browse"
    auth = {"Authorization": "Bearer browse-test"}
    params = {"kind": "conversation", "limit": 1}

    assert client.get(route, params=params).status_code in (401, 403)
    response = client.get(route, headers=auth, params=params)
    assert response.status_code == 200
    page = response.json()
    assert page["items"][0]["summary"]["completed_count"] == 2
    assert page["availability"] == "partial"
    assert page["high_watermark"] == 12
    assert "scope metadata" in page["reason"]
    store.inspect_browse.assert_called_once_with(
        "conversation",
        life_id="life",
        conversation_id=None,
        request_id=None,
        after_id=None,
        after_sequence=None,
        high_watermark=None,
        completed_watermark=None,
        limit=1,
    )
    assert (
        client.get(
            route, headers=auth, params={**params, "cursor": page["next_cursor"]}
        ).status_code
        == 200
    )
    assert store.inspect_browse.call_args.kwargs["completed_watermark"] == 11
    assert store.inspect_browse.call_args.kwargs["after_sequence"] == 9
    assert (
        client.get(
            route,
            headers=auth,
            params={**params, "life_id": "other", "cursor": page["next_cursor"]},
        ).status_code
        == 422
    )
    assert (
        client.get(
            route, headers=auth, params={**params, "cursor": "invalid"}
        ).status_code
        == 422
    )
    assert client.get(route, headers=auth, params={"limit": 201}).status_code == 422
    store.inspect_browse.return_value = None
    unknown = client.get(route, headers=auth, params={"life_id": "missing"})
    assert unknown.status_code == 200
    assert unknown.json()["availability"] == "unavailable"
