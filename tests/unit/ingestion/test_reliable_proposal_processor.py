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


def test_incomplete_recall_cannot_break_a_tie_and_reader_failure_precedes_writes():
    hcg, milvus = MagicMock(), MagicMock()
    hcg.get_nodes_batch.return_value = [
        {"uuid": "first", "name": "Taylor"},
        {"uuid": "second", "name": "Taylor"},
        {"uuid": "anchor", "name": "cove"},
    ]

    def search(**query):
        ids = ["second", "first"] if query["query_embedding"] == [0.0] else ["anchor"]
        return [{"uuid": uid, "score": 0.0} for uid in ids]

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
