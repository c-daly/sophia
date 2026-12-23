"""Inspection uses authenticated read-only routes and explicit availability."""

from unittest.mock import Mock

from fastapi.testclient import TestClient
from logos_observability.cognition import CognitiveCorrelation, DeliveryDetail
import pytest

from sophia.api.app import create_app
from sophia.cognition.experience_store import JournalReadPage, JournalScopePage
from sophia.cognition.inspection import CognitiveInspector
from sophia.operational_inspection import OperationalInspectionRecorder


pytestmark = pytest.mark.unit


def test_cognitive_inspection_routes_validate_auth_scope_and_availability(monkeypatch):
    monkeypatch.setenv("SOPHIA_API_TOKEN", "inspection-test")
    monkeypatch.setenv("SOPHIA_MEMORY_LIFE_ID", "life")
    app = create_app()
    store = Mock()
    store.inspect_page.return_value = JournalReadPage((), 12, None)
    store.inspect_scopes.return_value = JournalScopePage((("life", 12),), None)
    store.inspect_entry.return_value = None
    app.state.cognitive_inspector = CognitiveInspector(store, None)
    client = TestClient(app)
    headers = {"Authorization": "Bearer inspection-test"}
    base = "/diagnostics/cognition"

    assert client.get(f"{base}/timeline").status_code in (401, 403)
    assert (
        client.get(
            f"{base}/timeline", headers={"Authorization": "Bearer wrong"}
        ).status_code
        == 403
    )
    response = client.get(
        f"{base}/timeline", headers=headers, params={"after_sequence": 4}
    )
    assert response.status_code == 200
    assert response.json()["high_watermark"] == 12
    assert response.json()["records"] == []
    store.inspect_page.assert_called_once_with(
        "life",
        conversation_id=None,
        request_id=None,
        after_sequence=4,
        high_watermark=None,
        limit=50,
    )
    assert (
        client.get(
            f"{base}/timeline", headers=headers, params={"cursor": "invalid"}
        ).status_code
        == 422
    )
    response = client.get(f"{base}/scopes", headers=headers)
    assert response.status_code == 200
    assert response.json()["scopes"][0]["id"] == "life"
    assert client.get(f"{base}/events/unknown", headers=headers).status_code == 404
    assert (
        client.get(f"{base}/events/unknown/readback", headers=headers).status_code
        == 404
    )
    app.state.cognitive_inspector = None
    assert client.get(f"{base}/timeline", headers=headers).status_code == 503


def test_operational_paging_is_scoped_and_preserves_journal_watermark():
    store = Mock()
    store.inspect_page.return_value = JournalReadPage((), 12, None)
    store.inspect_entry.return_value = None
    operations = OperationalInspectionRecorder("life", capacity=5)

    def observed(status: str, request: str = "request") -> None:
        operations.record(
            DeliveryDetail(status=status),
            status,
            CognitiveCorrelation(conversation_id="conversation", request_id=request),
        )

    observed("claimed")
    observed("processed")
    observed("unrelated", "different")
    inspector = CognitiveInspector(store, None, operations=operations)
    page = inspector.timeline("life", "conversation", "request", None, None, 1)
    assert page.high_watermark == 12
    assert page.availability == "partial"
    assert [record.outcome for record in page.records] == ["claimed"]
    assert page.next_cursor is not None
    observed("acked")
    second = inspector.timeline(
        "life", "conversation", "request", page.next_cursor, None, 1
    )
    assert [record.outcome for record in second.records] == ["processed"]
    assert second.next_cursor is None
    assert second.high_watermark == 12
    assert inspector.event("life", page.records[0].record_id) == page.records[0]
    assert inspector.event("other", page.records[0].record_id) is None
    fresh = inspector.timeline("life", "conversation", "request", None, 12, 50)
    assert [record.outcome for record in fresh.records] == [
        "claimed",
        "processed",
        "acked",
    ]
    for _ in range(5):
        observed("later")
    expired = inspector.timeline(
        "life", "conversation", "request", page.next_cursor, None, 1
    )
    assert expired.records == ()
    assert expired.next_cursor is None
    assert expired.reason is not None and "expired" in expired.reason
