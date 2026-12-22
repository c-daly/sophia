"""Verify production orchestration and replay against real Cliste and Neo4j."""

import os
from datetime import datetime, timezone
from uuid import uuid4

from neo4j import GraphDatabase
import pytest

from sophia.api.models import HermesProposalRequest
from sophia.cognition.associative_enrichment import AssociationResult, GraphAnnotation
from sophia.cognition.continuing_memory import ContinuingMemory
from sophia.cognition.experience import ExperienceDecoder, ExperienceEncoder
from sophia.cognition.experience_service import ExperienceCoordinator
from sophia.cognition.experience_store import (
    CorruptExperienceStore,
    Neo4jExperienceStore,
)
from sophia.cognition.graph_bindings import Neo4jGraphBindingRegistry
from sophia.hcg_client import HCGClient
from sophia.ingestion.association_delivery import AssociationDelivery
from sophia.ingestion.association_store import (
    AssociationDeliveryPlan,
    Neo4jAssociationPlanStore,
)
from sophia.ingestion.conversation_delivery import ConversationDeliveryCoordinator

pytestmark = pytest.mark.integration


@pytest.fixture
def graph_life():
    variables = (
        "SOPHIA_DELIVERY_TEST_NEO4J_URI",
        "SOPHIA_DELIVERY_TEST_NEO4J_USER",
        "SOPHIA_DELIVERY_TEST_NEO4J_PASSWORD",
        "SOPHIA_DELIVERY_TEST_MARKER",
    )
    if not all(os.getenv(name) for name in variables):
        pytest.skip("explicitly marked disposable Neo4j required")
    uri, user, password, marker = (os.environ[name] for name in variables)
    with GraphDatabase.driver(uri, auth=(user, password)) as driver:
        with driver.session(database="neo4j") as session:
            assert (
                session.run(
                    "MATCH (n:SophiaDeliveryTestMarker {id:$marker}) RETURN count(n) AS count",
                    marker=marker,
                ).single(strict=True)["count"]
                == 1
            )
    hcg = HCGClient(neo4j_uri=uri, neo4j_username=user, neo4j_password=password)
    life = str(uuid4())
    nodes = {}
    try:
        for name in ("maria", "peter", "madrid", "oslo", "neighbour"):
            nodes[name] = hcg.add_node(name=name, node_type="entity", source="test")
        yield hcg, life, nodes
    finally:
        with hcg.driver.session(database="neo4j") as session:
            session.run(
                "MATCH (n {life_id:$life}) WHERE any(label IN labels(n) WHERE label IN $labels) "
                "DETACH DELETE n",
                life=life,
                labels=[
                    "SophiaMemoryLife",
                    "SophiaExperienceJournal",
                    "SophiaMemoryCheckpoint",
                    "SophiaMemoryChunk",
                    "SophiaGraphBinding",
                    "SophiaAssociationDelivery",
                ],
            ).consume()
        for node_uuid in nodes.values():
            hcg.delete_node(node_uuid)
        hcg.close()


class GraphResults:
    """Return actual existing graph identities from a stable processor outcome."""

    def __init__(self, nodes):
        self.nodes = nodes

    def process(self, proposal, *, processing_id):
        assert processing_id == proposal["proposal_id"]
        return {
            "stored_node_ids": [],
            "stored_edge_ids": [],
            "resolved_mentions": [
                {
                    "index": index,
                    "name": node["name"],
                    "node_uuid": self.nodes[node["name"]],
                }
                for index, node in enumerate(proposal.get("proposed_nodes", []))
                if node["name"] in self.nodes
            ],
            "relevant_context": [
                {
                    "node_uuid": self.nodes["neighbour"],
                    "name": "neighbour",
                    "type": "entity",
                }
            ],
            "processing_completed_at": proposal["generated_at"],
        }


def proposal(proposal_id, names, *, conversation="chat", text=None):
    return HermesProposalRequest(
        proposal_id=proposal_id,
        correlation_id=f"request-{proposal_id}",
        source_service="hermes",
        llm_provider="local",
        model="model",
        generated_at=datetime.now(timezone.utc).isoformat(),
        confidence=0.7,
        raw_text=text if text is not None else " ".join(names),
        proposed_nodes=[{"name": name} for name in names],
        metadata={"conversation_id": conversation, "role": "user"},
    )


def services(hcg, life, nodes):
    memory = ContinuingMemory(Neo4jExperienceStore(hcg.driver), life)
    experiences = ExperienceCoordinator(
        memory, ExperienceEncoder(), ExperienceDecoder()
    )
    registry = Neo4jGraphBindingRegistry(
        hcg, life, owned_transaction=experiences.run_owned_transaction
    )
    store = Neo4jAssociationPlanStore(
        hcg.driver,
        life,
        hcg.database,
        owned_transaction=experiences.run_owned_transaction,
    )
    processor = GraphResults(nodes)
    association = AssociationDelivery(experiences, registry, store)
    return (
        memory,
        experiences,
        store,
        ConversationDeliveryCoordinator(experiences, processor, association),
    )


def test_recalls_actual_prior_material_and_retries_original_decision(
    graph_life, monkeypatch
):
    hcg, life, nodes = graph_life
    first = proposal(
        "prior",
        ["maria", "peter", "madrid"],
        text="  Maria and Peter met in Madrid. 🦉\n",
    )
    query = proposal("query", ["maria", "peter"], text="Maria and Peter?")
    later = proposal("later", ["maria", "peter", "oslo"])
    memory, experiences, store, coordinator = services(hcg, life, nodes)
    try:
        result = coordinator.process_proposal(first)
        assert result.context == [
            {"node_uuid": nodes["neighbour"], "name": "neighbour", "type": "entity"}
        ]
        assert store.load(first.proposal_id).result.status == "miss"
        assert (
            hcg.get_node(nodes["neighbour"])["properties"].get("cliste_bindings")
            is None
        )
        assert hcg.get_node(nodes["maria"])["properties"]["cliste_bindings"][life]

        original_admit = experiences.admit

        def interrupt(experience, cues=None):
            if (
                experience.role == "graph_bound_annotation"
                and experience.request_id == query.correlation_id
            ):
                raise RuntimeError("interrupted after preparing the association")
            return original_admit(experience, cues)

        monkeypatch.setattr(experiences, "admit", interrupt)
        with pytest.raises(RuntimeError, match="interrupted"):
            coordinator.process_proposal(query)
        planned = store.load(query.proposal_id)
        assert planned.result.status == "accepted"
        assert planned.result.associated.node_uuid == nodes["madrid"]
        assert planned.result.contribution.text == first.raw_text
        assert planned.result.supporting_count == 1
        assert (
            planned.result.evidence[0].event_id
            == planned.result.contribution.annotation_event_id
        )

        monkeypatch.setattr(experiences, "admit", original_admit)
        coordinator.process_proposal(later)
    finally:
        memory.close()

    restored, _, restored_store, restarted = services(hcg, life, nodes)
    try:
        result = restarted.process_proposal(query)
        assert restored_store.load(query.proposal_id) == planned
        assert result.context[0]["node_uuid"] == nodes["neighbour"]
        association = result.context[1]
        assert association["node_uuid"] == nodes["madrid"]
        assert association["association"]["evidence"][0]["text"] == first.raw_text
        assert association["association"]["evidence"][0]["role"] == "user"
        count = restored.sequence
        assert restarted.process_proposal(query).context == result.context
        assert restored.sequence == count

        conflict = proposal("conflict", ["maria", "peter"])
        assert len(restarted.process_proposal(conflict).context) == 1
        assert restored_store.load(conflict.proposal_id).result.status == "ambiguous"

        separate = proposal("separate", ["maria", "peter"], conversation="other")
        assert len(restarted.process_proposal(separate).context) == 1
        assert restored_store.load(separate.proposal_id).result.status == "miss"

        # The original decision and memory remain immutable; an obsolete graph
        # reference cannot be republished as current associated context.
        hcg.update_node(nodes["madrid"], {"name": "changed meaning"})
        count = restored.sequence
        assert len(restarted.process_proposal(query).context) == 1
        assert restored_store.load(query.proposal_id) == planned
        assert restored.sequence == count
    finally:
        restored.close()


def test_upgrade_preserves_preexisting_annotation_and_records_incomplete_cues(
    graph_life,
):
    hcg, life, nodes = graph_life
    memory, experiences, store, coordinator = services(hcg, life, nodes)
    try:
        previous = proposal("previous", ["maria", "peter", "madrid"])
        legacy = ConversationDeliveryCoordinator(experiences, GraphResults(nodes))
        prior = legacy.process_proposal(previous)
        count = memory.sequence
        assert coordinator.process_proposal(previous).context == prior.context
        assert memory.sequence == count
        assert store.load(previous.proposal_id) is None

        incomplete = proposal("incomplete", ["maria", "missing"])
        assert len(coordinator.process_proposal(incomplete).context) == 1
        plan = store.load(incomplete.proposal_id)
        assert plan.annotation.bindings_complete is False
        assert [ref.name for ref in plan.annotation.bindings] == ["maria"]
        assert plan.result.status == "unavailable"

        empty = proposal("empty", [], text="Why?")
        assert len(coordinator.process_proposal(empty).context) == 1
        assert store.load(empty.proposal_id).result.status == "no_cue"
    finally:
        memory.close()


def test_prepared_large_decision_uses_verified_chunks(graph_life):
    hcg, life, nodes = graph_life
    memory, _, store, _ = services(hcg, life, nodes)
    try:
        plan = AssociationDeliveryPlan(
            input_digest="input",
            prepared_at=datetime.now(timezone.utc),
            annotation=GraphAnnotation(
                proposal_event_id="large-decision",
                proposal={"raw_text": "large material " * 40000},
                graph_result={},
                bindings=(),
                bindings_complete=True,
            ),
            result=AssociationResult(status="no_cue", cues=()),
        )
        assert store.save("large-decision", plan) == plan
        assert store.load("large-decision") == plan
        with hcg.driver.session(database="neo4j") as session:
            count = session.run(
                "MATCH (c:SophiaMemoryChunk {life_id:$life,record_key:'association:large-decision'}) "
                "RETURN count(c) AS count",
                life=life,
            ).single(strict=True)["count"]
            assert count > 1
            session.run(
                "MATCH (c:SophiaMemoryChunk {life_id:$life,record_key:'association:large-decision',position:0}) "
                "SET c.data=$corrupt",
                life=life,
                corrupt=bytearray(b"corrupted"),
            ).consume()
        with pytest.raises(CorruptExperienceStore):
            store.load("large-decision")
    finally:
        memory.close()
