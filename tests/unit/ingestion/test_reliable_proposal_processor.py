"""Ownership-aware reliable effects preserve stable allocations across interruption."""

from copy import deepcopy
from unittest.mock import MagicMock

import pytest

from sophia.ingestion.proposal_processing_store import (
    ProcessingState,
    ProposalProcessingError,
)
from sophia.ingestion.proposal_processor import ProposalProcessor
from sophia.maintenance import placement


class MemoryJournal:
    def __init__(self):
        self.life_id = "life"
        self.steps = {}
        self.result = None
        self.notified = False

    def begin(self, processing_id, proposal):
        return ProcessingState(deepcopy(self.steps), deepcopy(self.result))

    def remember(self, processing_id, key, value):
        return self.steps.setdefault(key, deepcopy(value))

    def apply_graph_effect(self, processing_id, key, operation):
        if key not in self.steps:
            self.steps[key] = deepcopy(operation(MagicMock()))
        return self.steps[key]

    def complete(self, processing_id, value):
        self.result = {**value, "processing_completed_at": "2026-12-22T00:00:00+00:00"}
        return self.result

    def notify(self, processing_id, publish):
        if not self.notified:
            publish()
            self.notified = True


def test_close_alias_and_ambiguous_names_without_memory_stay_separate():
    hcg, milvus = MagicMock(), MagicMock()
    hcg.get_nodes_batch.return_value = [
        {"uuid": "place", "name": "New York City"},
        {"uuid": "first", "name": "Taylor"},
        {"uuid": "second", "name": "Taylor"},
    ]
    milvus.search_similar.side_effect = [
        [{"uuid": "place", "score": 0.0}],
        [{"uuid": "first", "score": 0.0}, {"uuid": "second", "score": 0.1}],
        [{"uuid": "place", "score": 0.5}],
    ]
    proposal = {
        "proposed_nodes": [
            {"name": "NYC", "embedding": [0.0]},
            {"name": "Taylor", "embedding": [2.0]},
            {"name": "New York City", "embedding": [4.0]},
        ]
    }
    hcg.find_nodes_by_names.return_value = {}
    hcg.add_node.side_effect = ["alias", "third", "outside"]
    result = ProposalProcessor(hcg, milvus).process(proposal)
    hcg.get_nodes_batch.assert_called_once_with(["first", "place", "second"])
    assert result["stored_node_ids"] == ["alias", "third", "outside"]
    assert result["relevant_context"] == []


@pytest.mark.parametrize(
    "mentions, matches",
    [
        ([{"name": "Taylor"}], []),
        ([{"name": "Taylor", "embedding": [0.0]}], [["a"]]),
        ([{"name": "Taylor", "embedding": [0.0]}], [["a", "b"]]),
        (
            [
                {"name": "Taylor", "embedding": [0.0]},
                {"name": "Taylor", "embedding": [1.0]},
            ],
            [["a", "b"], ["a"]],
        ),
    ],
    ids=["no-vector", "single", "no-anchor", "anchor-is-a-candidate"],
)
def test_skips_memory_when_no_choice_can_use_an_encounter(mentions, matches):
    hcg, milvus = MagicMock(), MagicMock()
    hcg.find_nodes_by_names.return_value = {}
    hcg.get_nodes_batch.side_effect = lambda ids: [
        {"uuid": uid, "name": "Taylor"} for uid in ids
    ]
    milvus.search_similar.side_effect = [
        [{"uuid": uid, "score": 0.1} for uid in group] for group in matches
    ]
    reader = MagicMock(return_value={"status": "miss"})
    ProposalProcessor(hcg, milvus).process(
        {"proposed_nodes": mentions}, recognition=reader
    )
    reader.assert_not_called()


@pytest.mark.parametrize("other_distance", [0.0, 0.1])
def test_incomplete_recall_cannot_break_a_tie_and_reader_failure_precedes_writes(
    other_distance,
):
    hcg, milvus = MagicMock(), MagicMock()
    hcg.get_nodes_batch.return_value = [
        {"uuid": "first", "name": "Taylor"},
        {"uuid": "second", "name": "Taylor"},
        {"uuid": "anchor", "name": "cove"},
    ]

    def search(**query):
        ids = ["second", "first"] if query["query_embedding"] == [0.0] else ["anchor"]
        return [
            {"uuid": uid, "score": other_distance if uid == "first" else 0.0}
            for uid in ids
        ]

    milvus.search_similar.side_effect = search
    proposal = {
        "proposal_id": "p",
        "proposed_nodes": [
            {"name": "Taylor", "embedding": [0.0]},
            {"name": "cove", "embedding": [2.0]},
        ],
    }
    journal = MemoryJournal()
    processor = ProposalProcessor(hcg, milvus, processing_store=journal)
    reader = MagicMock(side_effect=RuntimeError("lost owner"))
    with pytest.raises(RuntimeError, match="lost owner"):
        processor.process(proposal, processing_id="p", recognition=reader)
    assert journal.steps == {}
    hcg.add_node.assert_not_called()
    milvus.batch_upsert_embeddings.assert_not_called()
    hcg.find_nodes_by_names.return_value = {}
    hcg.add_node.return_value = "new"
    incomplete = {
        "status": "matched",
        "truncated": True,
        "encounters": [
            {"nodes": ["second", "anchor"], "event_id": "prior"},
        ],
    }
    result = ProposalProcessor(hcg, milvus).process(
        proposal, recognition=lambda *_: incomplete
    )
    if other_distance == 0.0:
        assert result["stored_node_ids"] == []
        hcg.add_node.assert_not_called()
    else:
        assert result["stored_node_ids"] == ["new"]
    assert [item["node_uuid"] for item in result["relevant_context"]] == ["anchor"]


def test_lost_ownership_after_committed_graph_effect_preserves_receipt():
    hcg, milvus = MagicMock(), MagicMock()
    hcg.find_nodes_by_names.return_value = {}
    graph = {}
    stale = False

    def create(**kwargs):
        nonlocal stale
        allocated = kwargs["uuid"]
        graph[allocated] = {"uuid": allocated, "properties": kwargs["properties"]}
        stale = True
        return allocated

    def check_owner():
        if stale:
            raise RuntimeError("writer lost ownership")

    hcg.get_node.side_effect = graph.get
    hcg.add_node.side_effect = create
    proposal = {"proposal_id": "p", "proposed_nodes": [{"name": "input"}]}
    journal = MemoryJournal()
    processor = ProposalProcessor(
        hcg, milvus, processing_store=journal, ownership_check=check_owner
    )
    with pytest.raises(RuntimeError, match="lost ownership"):
        processor.process(proposal, processing_id="p")
    assert "node:0" in journal.steps
    assert "node:0:write" in journal.steps and journal.result is None
    assert hcg.add_node.call_count == 1
    stale = False
    recovered = ProposalProcessor(
        hcg, milvus, processing_store=journal, ownership_check=check_owner
    )
    result = recovered.process(proposal, processing_id="p")
    assert result["stored_node_ids"] == [journal.steps["node:0"]["uuid"]]
    assert result["resolved_mentions"] == [
        {"index": 0, "name": "input", "node_uuid": journal.steps["node:0"]["uuid"]}
    ]
    assert hcg.add_node.call_count == 1
    assert recovered.process(proposal, processing_id="p") == result


@pytest.mark.parametrize("first, second", [("type", "item"), ("item", "type")])
def test_identical_vectors_do_not_assign_a_relationship_by_search_order(first, second):
    """A newly searchable type and an existing node can carry the same name."""
    hcg, milvus, journal = MagicMock(), MagicMock(), MemoryJournal()
    nodes = {key: {"uuid": key, "name": "pilot"} for key in (first, second)}
    hcg.get_node.side_effect = nodes.get
    hcg.get_nodes_batch.side_effect = lambda ids: [nodes[k] for k in ids]
    hcg.find_nodes_by_names.side_effect = lambda names: {
        key: {"uuid": key} for key in names
    }
    matches = [{"uuid": first, "score": 0.0}, {"uuid": second, "score": 0.0}]
    milvus.search_similar.side_effect = lambda node_type, query_embedding, top_k: (
        matches[:top_k] if node_type == "Entity" else []
    )
    processor = ProposalProcessor(hcg, milvus, processing_store=journal)
    proposal = {
        "proposal_id": "p",
        "document_embedding": {"embedding": [0.6, 0.4]},
        "proposed_nodes": [{"name": "pilot", "embedding": [1.0, 0.0]}],
        "proposed_edges": [
            {"source_name": "pilot", "relation": "FLIES", "target_name": "plane"}
        ],
    }
    result = processor.process(proposal, processing_id="p")
    assert not result["resolved_mentions"]
    assert not result["stored_node_ids"] and not result["stored_edge_ids"]
    assert {c["node_uuid"] for c in result["relevant_context"]} == {first, second}
    assert journal.steps["node:0"]["action"] == "ambiguous"
    assert journal.steps["edge:0"]["action"] == "unresolved"
    hcg.add_node.assert_not_called()
    hcg.add_edge.assert_not_called()
    assert processor.process(proposal, processing_id="p") == result


def test_a_stale_vector_does_not_hide_a_live_type_with_the_same_embedding():
    hcg, milvus, journal = MagicMock(), MagicMock(), MemoryJournal()
    live = {"uuid": "live", "name": "pilot"}
    hcg.get_node.side_effect = {"live": live}.get
    hcg.get_nodes_batch.return_value = [live]
    hcg.find_nodes_by_names.return_value = {}
    milvus.search_similar.return_value = [
        {"uuid": "stale", "score": 0.0},
        {"uuid": "live", "score": 0.0},
    ]
    result = ProposalProcessor(hcg, milvus, processing_store=journal).process(
        {"proposal_id": "p", "proposed_nodes": [{"name": "pilot", "embedding": [1.0]}]},
        processing_id="p",
    )
    assert result["resolved_mentions"] == [
        {"index": 0, "name": "pilot", "node_uuid": "live"}
    ]
    hcg.add_node.assert_not_called()


def test_claim_requires_two_explicit_and_unambiguous_mentions():
    hcg = MagicMock()
    processor = ProposalProcessor(hcg, MagicMock())
    reports = [({"source_name": "A", "target_name": "B"}, "edge", True, "edge:0")]
    one = {"name": "A", "node_uuid": "a"}
    two = {"name": "B", "node_uuid": "b"}
    for mentions in ([one], [one, two, {"name": "B", "node_uuid": "other"}]):
        assert processor._apply_reports("conversation", mentions, [], reports) == {}
    hcg.apply_reports.assert_not_called()


def test_reply_context_carries_the_estimate_without_bookkeeping():
    context = ProposalProcessor._context_entry(
        {
            "properties": {
                "tags": ["custom"],
                "confidence": 0.4,
                "extraction_confidence": 0.95,
                "confidence_alpha": 1.0,
                "confidence_beta": 1.5,
                "confidence_source_for": "private",
                "__sophia_confidence_reports": "{}",
            }
        },
        {"uuid": "a", "score": 0.9},
    )
    assert context["properties"] == {"tags": ["custom"], "confidence": 0.4}


def test_reliable_identity_requires_durable_store():
    with pytest.raises(ProposalProcessingError, match="durable store"):
        ProposalProcessor(MagicMock(), MagicMock()).process({}, processing_id="p")


def test_strict_initial_placement_does_not_move_a_refined_node():
    hcg = MagicMock()
    hcg.query_edges_from.return_value = [
        {"id": "refined-edge", "relation": "IS_A", "target": "type"}
    ]
    assert (
        placement.attach(
            "child",
            "realm",
            hcg=hcg,
            children_of={},
            placed_by="root_fallback",
            edge_uuid="initial-edge",
            strict_initial=True,
        )
        == "refined-edge"
    )
    hcg.add_edge.assert_not_called()
    hcg.delete_edge.assert_not_called()


def test_strict_initial_placement_reports_absent_write():
    hcg = MagicMock()
    hcg.query_edges_from.return_value = []
    hcg.add_edge.return_value = "initial-edge"
    with pytest.raises(RuntimeError, match="not persisted"):
        placement.attach(
            "child",
            "realm",
            hcg=hcg,
            children_of={},
            placed_by="root_fallback",
            edge_uuid="initial-edge",
            strict_initial=True,
        )
