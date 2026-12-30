"""Authenticated interaction browsing, cursor isolation and legacy filtering."""

from datetime import datetime, timezone
import json
from unittest.mock import Mock

from fastapi.testclient import TestClient
import pytest

from sophia.api.app import create_app
from sophia.cognition.experience import (
    AdmissionReceipt,
    Experience,
    ExperienceKind,
    canonical_json,
)
from sophia.cognition.experience_store import JournalReadPage, JournalReadRecord
from sophia.cognition.inspection import CognitiveInspector
from sophia.ingestion.association_delivery import _event_id

pytestmark = pytest.mark.unit


def test_interaction_route_preserves_exact_scope_and_watermark(monkeypatch):
    monkeypatch.setenv("SOPHIA_API_TOKEN", "inspection-test")
    app = create_app()
    store = Mock()
    store.inspect_page.return_value = JournalReadPage((), 12, 4)
    app.state.cognitive_inspector = CognitiveInspector(store, None)
    client = TestClient(app)
    headers = {"Authorization": "Bearer inspection-test"}
    route = "/diagnostics/cognition/interactions"
    scope = {"life_id": "life", "conversation_id": "chat", "request_id": "turn"}

    assert client.get(route, params=scope).status_code in (401, 403)
    first = client.get(route, params=scope, headers=headers)
    assert first.status_code == 200
    cursor = first.json()["next_cursor"]
    assert cursor and first.json()["high_watermark"] == 12
    store.inspect_page.assert_called_once_with(
        "life",
        conversation_id="chat",
        request_id="turn",
        after_sequence=0,
        high_watermark=None,
        limit=50,
        roles=(
            "graph_annotation",
            "graph_bound_annotation",
            "association_query",
            "system",
            "user",
            "assistant",
            "proposal",
        ),
        include_payload=True,
    )
    store.inspect_page.return_value = JournalReadPage((), 12, None)
    second = client.get(route, params={**scope, "cursor": cursor}, headers=headers)
    assert second.status_code == 200
    assert second.json()["next_cursor"] is None
    assert store.inspect_page.call_args.kwargs["after_sequence"] == 4
    assert store.inspect_page.call_args.kwargs["high_watermark"] == 12
    assert (
        client.get(
            route,
            params={**scope, "request_id": "wrong", "cursor": cursor},
            headers=headers,
        ).status_code
        == 422
    )
    assert (
        client.get(route, params={**scope, "limit": 51}, headers=headers).status_code
        == 422
    )
    assert (
        client.get(
            "/diagnostics/cognition/timeline",
            params={**scope, "cursor": cursor},
            headers=headers,
        ).status_code
        == 422
    )


def test_unindexed_legacy_interactions_are_filtered_by_actual_scope_and_role():
    def legacy(sequence, conversation, role):
        event = Experience(
            life_id="life",
            event_id=f"event-{sequence}",
            conversation_id=conversation,
            request_id="turn",
            kind=ExperienceKind.PROCESSING_RESULT,
            source="sophia",
            role=role,
            occurred_at=datetime(2026, 12, 23, tzinfo=timezone.utc),
            content_json=canonical_json({"status": "completed"}),
        )
        return JournalReadRecord(
            sequence,
            event.event_id,
            {},
            None,
            json.dumps({"experience": event.wire_text()}).encode(),
        )

    store = Mock()
    store.inspect_page.return_value = JournalReadPage(
        (
            legacy(1, "chat", "graph_annotation"),
            legacy(2, "other", "graph_annotation"),
            legacy(3, "chat", "an_unrelated_stage"),
        ),
        3,
        None,
    )
    result = CognitiveInspector(store, None).interactions(
        "life", "chat", "turn", None, 50
    )
    assert result.availability == "partial"
    assert [record.record_id for record in result.records] == ["event-1"]
    assert result.records[0].reason == "journal admission has no completed receipt"


def committed(
    event_id,
    sequence,
    role,
    content,
    *,
    kind=ExperienceKind.PROCESSING_RESULT,
    source="sophia",
    related=(),
    request_id="turn",
):
    occurred_at = datetime(2026, 12, 23, tzinfo=timezone.utc)
    experience = Experience(
        life_id="life",
        event_id=event_id,
        conversation_id="chat",
        request_id=request_id,
        kind=kind,
        source=source,
        role=role,
        occurred_at=occurred_at,
        related_event_ids=related,
        content_json=canonical_json(content),
    )
    receipt = AdmissionReceipt(
        life_id="life",
        event_id=event_id,
        sequence=sequence,
        codec_version="test",
        whole_digest="whole",
        material_digest="material",
        material_members_digest="members",
        cue_members_digest="cues",
        time_digest="time",
        occurred_at=occurred_at,
    )
    return JournalReadRecord(
        sequence,
        event_id,
        {},
        receipt.to_bytes(),
        json.dumps({"experience": experience.wire_text()}).encode(),
    )


def test_bulk_graph_caps_lists_preserves_receipt_and_full_event_detail():
    nodes = [f"node-{i}" for i in range(120)]
    edges = [f"edge-{i}" for i in range(130)]
    related = tuple(f"event-{i}" for i in range(140))
    entry = committed(
        "graph",
        150,
        "graph_annotation",
        {
            "status": "completed",
            "result": {
                "stored_node_ids": nodes,
                "stored_edge_ids": edges,
                "resolved_mentions": [
                    {"index": i, "name": name, "node_uuid": name}
                    for i, name in enumerate(nodes)
                ],
            },
        },
        related=related,
    )
    store = Mock()
    store.inspect_page.return_value = JournalReadPage((entry,), 150, None)
    store.inspect_entry.return_value = entry
    inspector = CognitiveInspector(store, None)
    page = inspector.interactions("life", "chat", "turn", None, 50)
    (record,) = page.records
    assert page.availability == record.availability == "partial"
    assert "field limit" in record.reason
    assert record.detail.node_ids == tuple(nodes[:100])
    assert record.detail.edge_ids == tuple(edges[:100])
    assert len(record.detail.resolved_mentions) == 100
    assert record.correlation.related_event_ids == related[:100]
    assert len(record.references) == 100
    assert record.references[-1].kind == "retained_whole"
    full = inspector.event("life", "graph")
    assert full.detail.node_ids == tuple(nodes)
    assert full.detail.edge_ids == tuple(edges)
    assert full.correlation.related_event_ids == related
    assert len(full.references) == 141


def test_direct_speech_links_the_cue_and_support_without_a_graph_query():
    context = committed(
        "context",
        3,
        "system",
        {
            "payload": {
                "provider_request_prepared": True,
                "context_status": "hit",
                "context": [
                    {
                        "kind": "association",
                        "association": {
                            "relation": "recollection",
                            "cue_event_id": "question",
                            "evidence": [
                                {"event_id": "earlier", "text": "private quotation"}
                            ],
                        },
                    }
                ],
            }
        },
        kind=ExperienceKind.CONTEXT,
        source="hermes",
    )
    store = Mock()
    store.inspect_page.return_value = JournalReadPage((context,), 3, None)
    (record,) = (
        CognitiveInspector(store, None)
        .interactions("life", "chat", "turn", None, 50)
        .records
    )
    assert [(ref.relation, ref.id) for ref in record.detail.association_references] == [
        ("cached_cue", "question"),
        ("cached_support", "earlier"),
    ]
    assert "private quotation" not in record.model_dump_json()
    store.inspect_entry.assert_not_called()


def test_bulk_graph_oversized_string_keeps_actual_receipt_only():
    entry = committed(
        "graph",
        1,
        "graph_annotation",
        {"status": "completed", "result": {"stored_node_ids": ["x" * 150000]}},
    )
    store = Mock()
    store.inspect_page.return_value = JournalReadPage((entry,), 1, None)
    store.inspect_entry.return_value = entry
    inspector = CognitiveInspector(store, None)
    (record,) = inspector.interactions("life", None, None, None, 50).records
    assert record.availability == "partial"
    assert "byte limit" in record.reason
    assert record.detail.kind == "receipt"
    assert record.detail.whole_digest == "whole"
    assert inspector.event("life", "graph").detail.node_ids == ("x" * 150000,)


@pytest.mark.parametrize(
    "query_sequence,associated,expected",
    [
        (2, "node", True),
        (2, "different-node", False),
        (4, "node", False),
    ],
)
def test_cached_query_preserves_proposal_reference_and_verifies_retained_query(
    query_sequence, associated, expected
):
    proposal = "proposal"
    query_id = _event_id("association-query", proposal)
    bound_id = _event_id("graph-bound-annotation", proposal)
    context = committed(
        "context",
        3,
        "system",
        {
            "payload": {
                "provider_request_prepared": True,
                "context_status": "hit",
                "context": [
                    {"node_uuid": "node", "association": {"query_event_id": proposal}}
                ],
            }
        },
        kind=ExperienceKind.CONTEXT,
        source="hermes",
        request_id="later-turn",
    )
    query = committed(
        query_id,
        query_sequence,
        "association_query",
        {"status": "accepted", "associated": {"node_uuid": associated}},
        related=(bound_id,),
    )
    bound = committed(
        bound_id,
        1,
        "graph_bound_annotation",
        {"proposal_event_id": proposal},
        related=(proposal,),
    )
    store = Mock()
    store.inspect_page.return_value = JournalReadPage((context,), 4, None)
    store.inspect_entry.side_effect = lambda life, identity: {
        query_id: query,
        bound_id: bound,
    }.get(identity)
    (record,) = (
        CognitiveInspector(store, None)
        .interactions("life", "chat", "later-turn", None, 50)
        .records
    )
    assert record.detail.association_references[0].id == proposal
    assert record.detail.association_references[0].relation == "cached_query_proposal"
    if expected:
        assert record.availability == "available"
        verified = record.detail.association_references[1]
        assert (verified.id, verified.relation, verified.life_id, verified.digest) == (
            query_id,
            "cached_query",
            "life",
            "whole",
        )
    else:
        assert record.availability == "partial"
        assert len(record.detail.association_references) == 1
        assert "could not be verified" in record.reason
