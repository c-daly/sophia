"""Recover proposal graph effects against a marked disposable Neo4j instance."""

from collections import defaultdict
from datetime import datetime
import os
from uuid import uuid4

from neo4j import GraphDatabase
import pytest

from sophia.hcg_client import HCGClient
from sophia.ingestion.proposal_processing_store import (
    Neo4jProposalProcessingStore,
    ProposalProcessingConflict,
)
from sophia.ingestion.proposal_processor import (
    EmbeddingPersistenceError,
    ProposalProcessor,
)
from sophia.maintenance import placement

pytestmark = pytest.mark.integration


@pytest.fixture
def delivery_graph():
    names = (
        "SOPHIA_DELIVERY_TEST_NEO4J_URI",
        "SOPHIA_DELIVERY_TEST_NEO4J_USER",
        "SOPHIA_DELIVERY_TEST_NEO4J_PASSWORD",
        "SOPHIA_DELIVERY_TEST_MARKER",
    )
    if not all(os.getenv(name) for name in names):
        pytest.skip("explicitly marked disposable Neo4j required for proposal tests")
    uri, user, password, marker = (os.environ[name] for name in names)
    with GraphDatabase.driver(uri, auth=(user, password)) as driver:
        with driver.session(database="neo4j") as session:
            count = session.run(
                "MATCH (n:SophiaDeliveryTestMarker {id:$marker}) RETURN count(n) AS count",
                marker=marker,
            ).single(strict=True)["count"]
            assert count == 1, "disposable proposal database marker absent"
    hcg = HCGClient(neo4j_uri=uri, neo4j_username=user, neo4j_password=password)
    life = str(uuid4())
    event = str(uuid4())
    cleanup = []

    def create(name: str):
        uuid = hcg.add_node(name=name, node_type="entity", source="proposal-test")
        cleanup.append(uuid)
        return uuid

    try:
        if not hcg.find_nodes_by_names(["entity"]).get("entity"):
            create("entity")
        yield hcg, life, event, create
    finally:
        with hcg.driver.session(database="neo4j") as session:
            created = session.run(
                "MATCH (n:Node {proposal_processing_id:$event}) RETURN n.uuid AS uuid",
                event=event,
            ).value()
        for uuid in (*created, *cleanup):
            hcg.delete_node(uuid)
        with hcg.driver.session(database="neo4j") as session:
            session.run(
                "MATCH (p {life_id:$life}) WHERE p:SophiaProposalProcessing OR p:SophiaProposalStep "
                "DETACH DELETE p",
                life=life,
            ).consume()
        hcg.close()


class ControlledMilvus:
    """Actual keyed-upsert semantics with a controlled ambiguous write failure."""

    def __init__(self):
        self.rows = defaultdict(dict)
        self.searches = []
        self.writes = []
        self.fail_after_write = None

    def search_similar(self, node_type, query_embedding, top_k):
        self.searches.append((node_type, query_embedding, top_k))
        matches = [
            {
                "uuid": uuid,
                "score": sum(
                    (a - b) ** 2 for a, b in zip(vector, query_embedding, strict=True)
                ),
            }
            for uuid, vector in self.rows[node_type].items()
        ]
        return sorted(matches, key=lambda match: match["score"])[:top_k]

    def batch_upsert_embeddings(self, node_type, embeddings):
        self.writes.append(node_type)
        for row in embeddings:
            self.rows[node_type][row["uuid"]] = row["embedding"]
        if self.fail_after_write == node_type:
            self.fail_after_write = None
            raise RuntimeError("lost acknowledgement after keyed upsert")


def proposal_for(event):
    return {
        "proposal_id": event,
        "source_service": "hermes",
        "raw_text": "An assistant produced this claim.",
        "confidence": 0.61,
        "metadata": {
            "experience_delivery": {
                "event_id": event,
                "role": "assistant",
                "kind": "proposal",
                "conversation_id": "conversation",
                "request_id": "request",
                "occurred_at": "2026-12-22T00:00:00+00:00",
            }
        },
        "document_embedding": {"embedding": [0.9, 0.9]},
        "proposed_nodes": [
            {
                "name": event + " A",
                "type": "entity",
                "embedding": [0.0, 0.0],
                "model": "test",
                "properties": {"uuid": "untrusted-override"},
            },
            {
                "name": event + " A repeat",
                "type": "entity",
                "embedding": [0.01, 0.01],
                "model": "test",
            },
            {
                "name": event + " B",
                "type": "entity",
                "embedding": [2.0, 2.0],
                "model": "test",
            },
        ],
        "proposed_edges": [
            {
                "source_name": event + " A repeat",
                "target_name": event + " B",
                "relation": "RELATED_TO",
                "confidence": 0.35,
                "embedding": [0.2, 0.3],
                "model": "test",
            },
            {
                "source_name": event + " A",
                "target_name": event + " unresolved",
                "relation": "RELATED_TO",
            },
        ],
    }


def test_resume_partial_graph_and_vector_effects_without_reresolving(delivery_graph):
    hcg, life, event, create = delivery_graph
    known = create(event + " known context")
    milvus = ControlledMilvus()
    milvus.rows["Entity"][known] = [0.9, 0.9]
    milvus.fail_after_write = "Entity"
    proposal = proposal_for(event)
    store = Neo4jProposalProcessingStore(hcg.driver, life)
    processor = ProposalProcessor(hcg, milvus, processing_store=store)
    with pytest.raises(EmbeddingPersistenceError, match="ingestion did not complete"):
        processor.process(proposal, processing_id=event)

    retained = store.begin(event, proposal)
    assert retained.result is None
    first = retained.steps["node:0"]["uuid"]
    second = retained.steps["node:2"]["uuid"]
    edge = retained.steps["edge:0"]["uuid"]
    assert retained.steps["node:1"]["uuid"] == first
    assert retained.steps["edge:1"]["action"] == "unresolved"
    assert first != "untrusted-override"
    assert hcg.get_node(first)["properties"]["derivation"] == "imagined"
    assert hcg.get_node(first)["properties"]["experience_role"] == "assistant"
    original = hcg.get_node(first)["properties"]["created"]
    assert hcg.get_edge(edge)["properties"]["derivation"] == "imagined"
    assert hcg.get_edge(edge)["properties"]["confidence"] == pytest.approx(0.35)
    assert milvus.writes == ["Entity", "Edge"]
    search_count = len(milvus.searches)

    # A restarted processor sees a now-changed vector index. The retained
    # original resolution and context, not a repeated search, decide its writes.
    successor = ProposalProcessor(
        hcg, milvus, processing_store=Neo4jProposalProcessingStore(hcg.driver, life)
    )
    completed = successor.process(proposal, processing_id=event)
    assert completed["stored_node_ids"] == [first, second]
    assert completed["stored_edge_ids"] == [edge]
    assert completed["resolved_mentions"] == [
        {"index": 0, "name": event + " A", "node_uuid": first},
        {"index": 1, "name": event + " A repeat", "node_uuid": first},
        {"index": 2, "name": event + " B", "node_uuid": second},
    ]
    assert (
        completed["relevant_context"] == retained.steps["context"]["relevant_context"]
    )
    assert (
        datetime.fromisoformat(completed["processing_completed_at"]).utcoffset()
        is not None
    )
    assert hcg.get_node(first)["properties"]["created"] == original
    assert len(milvus.searches) == search_count
    assert milvus.writes == ["Entity", "Edge", "Entity"]
    assert set(milvus.rows["Entity"]) == {known, first, second}
    assert set(milvus.rows["Edge"]) == {edge}
    assert successor.process(proposal, processing_id=event) == completed
    assert milvus.writes == ["Entity", "Edge", "Entity"]
    with pytest.raises(ProposalProcessingConflict):
        successor.process({**proposal, "raw_text": "different"}, processing_id=event)


def test_resume_graph_commit_when_node_and_edge_responses_are_lost(
    delivery_graph, monkeypatch
):
    hcg, life, event, _ = delivery_graph
    proposal = proposal_for(event)
    proposal["document_embedding"] = None
    proposal["metadata"]["experience_delivery"]["role"] = "user"
    store = Neo4jProposalProcessingStore(hcg.driver, life)
    milvus = ControlledMilvus()
    original_node = hcg.add_node

    def lost_node(**kwargs):
        original_node(**kwargs)
        raise RuntimeError("lost node write acknowledgement")

    processor = ProposalProcessor(hcg, milvus, processing_store=store)
    with monkeypatch.context() as patch:
        patch.setattr(hcg, "add_node", lost_node)
        with pytest.raises(RuntimeError, match="lost node"):
            processor.process(proposal, processing_id=event)
    state = store.begin(event, proposal)
    first = state.steps["node:0"]["uuid"]
    original_created = hcg.get_node(first)["properties"]["created"]
    assert hcg.get_node(first)["properties"]["derivation"] == "observed"
    assert "node:0:write" not in state.steps

    original_edge = hcg.add_edge

    def lost_edge(*args, **kwargs):
        result = original_edge(*args, **kwargs)
        if kwargs.get("relation") == "RELATED_TO":
            raise RuntimeError("lost edge write acknowledgement")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(hcg, "add_edge", lost_edge)
        with pytest.raises(RuntimeError, match="lost edge"):
            ProposalProcessor(hcg, milvus, processing_store=store).process(
                proposal, processing_id=event
            )
    state = store.begin(event, proposal)
    edge = state.steps["edge:0"]["uuid"]
    assert "edge:0:write" not in state.steps and hcg.get_edge(edge)
    completed = ProposalProcessor(hcg, milvus, processing_store=store).process(
        proposal, processing_id=event
    )
    assert completed["stored_edge_ids"] == [edge]
    assert completed["stored_node_ids"][0] == first
    assert hcg.get_node(first)["properties"]["created"] == original_created
    with hcg.driver.session(database="neo4j") as session:
        rows = session.run(
            "MATCH (n:Node {proposal_processing_id:$event}) RETURN n.uuid AS id",
            event=event,
        ).value()
        assert set(rows) == {
            *completed["stored_node_ids"],
            *completed["stored_edge_ids"],
        }


def test_retry_of_initial_placement_keeps_refined_parent(delivery_graph, monkeypatch):
    hcg, life, event, create = delivery_graph
    proposal = proposal_for(event)
    proposal["document_embedding"] = None
    proposal["proposed_nodes"] = proposal["proposed_nodes"][:1]
    proposal["proposed_edges"] = []
    store = Neo4jProposalProcessingStore(hcg.driver, life)
    original = store.remember

    def lose_parking_receipt(processing_id, step, value):
        if step == "node:0:park":
            raise RuntimeError("lost parking receipt")
        return original(processing_id, step, value)

    milvus = ControlledMilvus()
    with monkeypatch.context() as patch:
        patch.setattr(store, "remember", lose_parking_receipt)
        with pytest.raises(RuntimeError, match="lost parking"):
            ProposalProcessor(hcg, milvus, processing_store=store).process(
                proposal, processing_id=event
            )
    state = store.begin(event, proposal)
    node = state.steps["node:0"]["uuid"]
    parent = create(event + " refined parent")
    placement.reparent(node, parent, hcg=hcg, children_of={}, placed_by="root_fallback")
    before = hcg.query_edges_from(node)
    assert len(before) == 1 and before[0]["target"] == parent
    result = ProposalProcessor(hcg, milvus, processing_store=store).process(
        proposal, processing_id=event
    )
    assert result["stored_node_ids"] == [node]
    assert hcg.query_edges_from(node) == before


def test_same_processing_id_in_two_lives_is_independent(delivery_graph):
    hcg, life, event, create = delivery_graph
    first_name, second_name = event + " first", event + " second"
    create(first_name)
    create(second_name)
    other_life = str(uuid4())
    proposal = {
        "proposal_id": event,
        "proposed_edges": [
            {
                "source_name": first_name,
                "target_name": second_name,
                "relation": "RELATED_TO",
                "confidence": 0.3,
            }
        ],
    }
    milvus = ControlledMilvus()
    try:
        first_processor = ProposalProcessor(
            hcg, milvus, processing_store=Neo4jProposalProcessingStore(hcg.driver, life)
        )
        first = first_processor.process(proposal, processing_id=event)
        [edge] = first["stored_edge_ids"]
        updated = {
            **proposal,
            "proposed_edges": [{**proposal["proposed_edges"][0], "confidence": 0.7}],
        }
        second = ProposalProcessor(
            hcg,
            milvus,
            processing_store=Neo4jProposalProcessingStore(hcg.driver, other_life),
        ).process(updated, processing_id=event)
        assert second["stored_edge_ids"] == [edge]
        props = hcg.get_edge(edge)["properties"]
        assert props["proposal_processing_life_id"] == other_life
        assert props["confidence"] == pytest.approx(0.7)
        assert first_processor.process(proposal, processing_id=event) == first
        assert hcg.get_edge(edge)["properties"] == props
    finally:
        with hcg.driver.session(database="neo4j") as session:
            session.run(
                "MATCH (p {life_id:$life}) WHERE p:SophiaProposalProcessing OR p:SophiaProposalStep "
                "DETACH DELETE p",
                life=other_life,
            ).consume()
