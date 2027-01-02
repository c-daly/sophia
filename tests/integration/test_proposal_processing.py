"""Recover proposal graph effects against a marked disposable Neo4j instance."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import os
from uuid import uuid4

from logos_events.language import user_observation_id, user_proposal_id
from neo4j import GraphDatabase
import pytest

from sophia.cognition.experience_store import Neo4jExperienceStore, OwnershipError
from sophia.hcg_client import HCGClient
from sophia.ingestion.proposal_processing_store import (
    Neo4jProposalProcessingStore,
    ProposalProcessingConflict,
    ProposalProcessingError,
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
                "MATCH (p {life_id:$life}) WHERE p:SophiaProposalProcessing OR p:SophiaProposalStep OR p:SophiaMemoryLife "
                "OR p:SophiaRelationshipReport OR p:SophiaRelationshipChange "
                "OR p:SophiaAssociationDelivery OR p:SophiaGraphBinding "
                "OR p:SophiaMemoryChunk OR p:SophiaExperienceJournal "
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


def proposal_for(event, *, names=None):
    # Delivery IDs change on every turn. Repeating a claim requires repeating
    # its mentions, even when each turn supplies identical vectors.
    subject, target = names or (event + " A", event + " B")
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
                "name": subject,
                "type": "entity",
                "embedding": [0.0, 0.0],
                "model": "test",
                "properties": {"uuid": "untrusted-override"},
            },
            {
                "name": subject,
                "type": "entity",
                "embedding": [0.01, 0.01],
                "model": "test",
            },
            {
                "name": target,
                "type": "entity",
                "embedding": [2.0, 2.0],
                "model": "test",
            },
        ],
        "proposed_edges": [
            {
                "source_name": subject,
                "target_name": target,
                "relation": "RELATED_TO",
                "confidence": 0.35,
                "embedding": [0.2, 0.3],
                "model": "test",
            },
            {
                "source_name": subject,
                "target_name": event + " unresolved",
                "relation": "RELATED_TO",
            },
        ],
    }


@pytest.mark.parametrize("points", [(0.0, 1.0, 0.6), (1.0, 0.0, 0.6)])
def test_competing_pending_mentions_stay_separate_in_either_order(
    delivery_graph, points
):
    hcg, life, event, _ = delivery_graph
    milvus = ControlledMilvus()
    store = Neo4jProposalProcessingStore(hcg.driver, life)
    processor = ProposalProcessor(hcg, milvus, processing_store=store)
    proposal = {
        "proposal_id": event,
        "proposed_nodes": [
            *({"name": "Taylor", "embedding": [x]} for x in points),
            {"name": "cove", "embedding": [4.0]},
        ],
        "proposed_edges": [
            {
                "source_name": "cove",
                "target_name": "Taylor",
                "relation": "HAS_RESIDENT",
            },
            {"source_name": "Taylor", "target_name": "cove", "relation": "LIVES_AT"},
        ],
    }
    result = processor.process(proposal, processing_id=event)
    ids = [m["node_uuid"] for m in result["resolved_mentions"]]
    assert len(set(ids)) == 4
    assert set(milvus.rows["Entity"]) == set(ids)
    steps = store.begin(event, proposal).steps
    decision = steps["node:2"]["inspection"]
    assert decision["recognition"] == "ambiguous"
    assert set(decision["pending_candidate_uuids"]) == set(ids[:2])
    assert "selected_uuid" not in decision
    assert not result["stored_edge_ids"]
    assert steps["edge:0"]["action"] == steps["edge:1"]["action"] == "unresolved"
    assert processor.process(proposal, processing_id=event) == result


@pytest.mark.parametrize("stored", [True, False], ids=["existing", "same-proposal"])
def test_nearby_nights_keep_their_own_edge_targets(delivery_graph, stored):
    hcg, life, event, create = delivery_graph
    mill = ControlledMilvus()
    if stored:
        previous = create("night two")
        mill.rows["Entity"][previous] = [0.0]
    proposal = proposal_for(event)
    proposal["document_embedding"] = None
    nights = {
        "night one": -3.0,
        "night two": 0.0,
        "night three": 0.3814**0.5,
        "night four": 3.0,
    }
    proposal["proposed_nodes"] = [
        {"name": name, "embedding": [value]}
        for name, value in {"bell": 7.0, **nights}.items()
    ]
    proposal["proposed_edges"] = [
        {
            "source_name": "bell",
            "target_name": name,
            "relation": "SILENT_AT" if index % 2 else "RINGS_AT",
        }
        for index, name in enumerate(nights)
    ]
    proposal["proposed_edges"].append(
        {"source_name": "bell", "target_name": "night thirty", "relation": "RINGS_AT"}
    )
    store = Neo4jProposalProcessingStore(hcg.driver, life)
    processor = ProposalProcessor(hcg, mill, processing_store=store)

    result = processor.process(
        proposal,
        processing_id=event,
        recognition=lambda *_: pytest.fail("no competing stored candidates"),
    )
    mentions = {m["name"]: m["node_uuid"] for m in result["resolved_mentions"]}
    assert len(set(mentions.values())) == 5
    assert len(result["stored_edge_ids"]) == 4
    if stored:
        assert mentions["night two"] == previous
    for edge_id, expected in zip(
        result["stored_edge_ids"], proposal["proposed_edges"][:4], strict=True
    ):
        edge = hcg.get_edge(edge_id)
        assert edge["source"] == mentions["bell"]
        assert edge["target"] == mentions[expected["target_name"]]
        assert edge["relation"] == expected["relation"]
    steps = store.begin(event, proposal).steps
    assert steps["recognition"]["memory"]["status"] == "not_needed"
    assert steps["node:3"]["inspection"]["recognition"] == "possible_alias"
    assert steps["node:3"]["inspection"]["distance"] == pytest.approx(0.3814)
    assert steps["edge:4"]["action"] == "unresolved"


def report_for(conversation, request, assertion="affirmed", *, names=None):
    event = user_proposal_id(conversation, request)
    proposal = proposal_for(
        event, names=names or (conversation + " A", conversation + " B")
    )
    proposal["correlation_id"] = request
    proposal["metadata"]["experience_delivery"].update(
        conversation_id=conversation,
        request_id=request,
        role="user",
        related_event_ids=[user_observation_id(conversation, request)],
    )
    edge = proposal["proposed_edges"][0]
    edge["properties"] = {
        "assertion": assertion,
        "confidence": 1.0,
        "confidence_alpha": 1e9,
        "confidence_source_for": conversation,
        "experience_role": "assistant",
    }
    # Two mentions of the same claim in one delivery give only one vote.
    proposal["proposed_edges"] = [edge, dict(edge)]
    return proposal


def test_reports_follow_resolved_claims_and_keep_the_original_evidence(delivery_graph):
    hcg, life, conversation, _ = delivery_graph
    milvus = ControlledMilvus()
    store = Neo4jProposalProcessingStore(hcg.driver, life)

    def submit(proposal):
        return ProposalProcessor(hcg, milvus, processing_store=store).process(
            proposal, processing_id=proposal["proposal_id"]
        )

    report = report_for(conversation, "first")
    first = submit(report)
    a, b = first["stored_node_ids"]
    edge, duplicate = first["stored_edge_ids"]
    try:
        assert duplicate == edge
        original = hcg.get_edge(edge)["properties"]
        assert original["experience_role"] == "user"
        assert original["confidence"] == pytest.approx(0.6)
        assert original["extraction_confidence"] == pytest.approx(0.35)
        for node in (a, b):
            assert hcg.get_node(node)["properties"]["confidence"] == pytest.approx(0.6)
            [parent] = [
                e for e in hcg.query_edges_from(node) if e["relation"] == "IS_A"
            ]
            assert parent["properties"]["confidence"] == 0.5
        assert submit(report) == first
        echo = proposal_for(
            str(uuid4()), names=(conversation + " A", conversation + " B")
        )
        assert submit(echo)["stored_edge_ids"] == [edge]
        submit(report_for(conversation, "question", "unasserted"))
        assert hcg.get_edge(edge)["properties"] == original
        assert hcg.get_node(a)["properties"]["confidence"] == pytest.approx(0.6)
        confirmation = report_for(conversation, "second")
        assert submit(confirmation)["stored_node_ids"] == []
        assert hcg.get_edge(edge)["properties"]["confidence"] == pytest.approx(0.625)
        assert hcg.get_node(a)["properties"]["confidence"] == pytest.approx(0.625)
        submit(report_for(conversation, "third", "denied"))
        assert hcg.get_edge(edge)["properties"]["confidence"] == pytest.approx(
            1.5 / 2.75
        )
        assert hcg.get_node(b)["properties"]["confidence"] > 0.625
        assert submit(report) == first
        assert hcg.get_edge(edge)["properties"]["confidence"] == pytest.approx(
            1.5 / 2.75
        )
    finally:
        hcg.delete_node(a)
        hcg.delete_node(b)


def test_same_vectors_with_different_names_cannot_confirm_a_claim(delivery_graph):
    hcg, life, conversation, create = delivery_graph
    a, b = create("Ford sedan"), create("car")
    edge = hcg.add_edge(a, b, "RELATED_TO")
    original = hcg.get_edge(edge)["properties"]
    milvus = ControlledMilvus()
    milvus.rows["Entity"].update({a: [0.0, 0.0], b: [2.0, 2.0]})
    processor = ProposalProcessor(
        hcg, milvus, processing_store=Neo4jProposalProcessingStore(hcg.driver, life)
    )
    proposal = report_for(conversation, "different", names=("sedan", "car"))
    result = processor.process(proposal, processing_id=proposal["proposal_id"])
    try:
        [separate] = result["stored_node_ids"]
        assert separate != a
        assert len(result["stored_edge_ids"]) == 2
        assert edge not in result["stored_edge_ids"]
        assert hcg.get_edge(edge)["properties"] == original
    finally:
        for node in result["stored_node_ids"]:
            hcg.delete_node(node)


def test_locally_tagged_source_weighs_reports_and_retains_tags(delivery_graph):
    hcg, life, conversation, create = delivery_graph
    source = create("reliability " + conversation)
    hcg.update_node(
        source,
        {
            "tags": ["source_reliability", "another-tag"],
            "confidence_source_for": conversation,
            "confidence": 0.9,
        },
    )
    hcg.add_node(name="rating " + conversation, node_type="concept", uuid=source)
    assert hcg.get_node(source)["properties"]["tags"] == [
        "source_reliability",
        "another-tag",
    ]
    processor = ProposalProcessor(
        hcg,
        ControlledMilvus(),
        processing_store=Neo4jProposalProcessingStore(hcg.driver, life),
    )
    proposal = report_for(conversation, "attributed")
    first = processor.process(proposal, processing_id=proposal["proposal_id"])
    a, b = first["stored_node_ids"]
    edge = first["stored_edge_ids"][0]
    try:
        assert hcg.get_edge(edge)["properties"]["confidence"] == pytest.approx(
            1.9 / 2.9
        )
        other = report_for(
            str(uuid4()),
            "unattributed",
            "denied",
            names=(conversation + " A", conversation + " B"),
        )
        processor.process(other, processing_id=other["proposal_id"])
        assert hcg.get_edge(edge)["properties"]["confidence"] == pytest.approx(
            1.9 / 3.4
        )
        assert hcg.get_node(source)["properties"]["confidence"] == 0.9
        hcg.update_node(source, {"confidence": 0.1})
        assert hcg.repair_confidence() >= 3
        after = hcg.get_edge(edge)["properties"]
        assert after["confidence"] == pytest.approx(1.1 / 2.6)
        assert after["confidence_unattributed_against"] == 1
        assert hcg.repair_confidence() == 0
        assert hcg.get_edge(edge)["properties"] == after
    finally:
        hcg.delete_node(a)
        hcg.delete_node(b)


def test_repair_is_bounded_idempotent_and_keeps_authored_values(delivery_graph):
    hcg, _, event, create = delivery_graph
    a, b = create(event + " A"), create(event + " B")
    edge = hcg.add_edge(a, b, "IS_A", properties={"placed_by": "name_reuse"})
    hcg._execute_query(
        "MATCH (a:Node {uuid:$a}), (b:Node {uuid:$b}), (e:Node {uuid:$edge}) "
        "SET a.confidence=0.0, b.confidence='bogus' REMOVE e.confidence",
        {"a": a, "b": b, "edge": edge},
    )
    assert hcg.repair_confidence() >= 2
    assert hcg.get_node(a)["properties"]["confidence"] == 0
    assert hcg.get_node(b)["properties"]["confidence"] == 0.5
    assert hcg.get_edge(edge)["properties"]["confidence"] == 0.6
    assert hcg.repair_confidence() == 0

    # A legacy delivery with no original score needs both a default and an
    # indication that its new score is no longer an old extraction estimate.
    hcg._execute_query(
        "MATCH (n:Node {uuid:$id}) SET n.source='hermes', "
        "n.proposal_processing_id=$event REMOVE n.confidence",
        {"id": b, "event": event},
    )
    assert hcg.repair_confidence() == 1
    hcg.update_node(b, {"confidence": 0.75})
    props = hcg.get_node(b)["properties"]
    assert props["confidence_prior"] == props["confidence"] == 0.75
    assert "extraction_confidence" not in props
    assert hcg.repair_confidence() == 0


def test_trust_is_scoped_to_the_explicit_claim_and_cannot_support_itself(
    delivery_graph,
):
    hcg, life, conversation, create = delivery_graph
    agent = create(conversation + " agent")
    topic = create(conversation + " topic")
    fact = create(conversation + " report")
    source = hcg.add_edge(
        agent,
        topic,
        "RELIABLE_FOR",
        properties={
            "tags": ["source_reliability"],
            "confidence_source_for": conversation,
            "confidence": 0.8,
        },
    )
    store = Neo4jProposalProcessingStore(hcg.driver, life)
    store.begin(conversation, {"proposal_id": conversation})

    def apply(tx):
        with hcg.in_transaction(tx):
            return hcg.apply_reports(
                {fact: True, source: True}, conversation_id=conversation
            )

    scores = store.apply_graph_effect(conversation, "confidence", apply)
    assert scores == {fact: pytest.approx(1.8 / 2.8)}
    assert hcg.get_edge(source)["properties"]["confidence"] == 0.8
    assert hcg.get_node(agent)["properties"]["confidence"] == 0.5
    assert "confidence_source_for" not in hcg.get_edge(source)["properties"]
    assert "__sophia_confidence_reports" not in hcg.get_node(fact)["properties"]
    # Withdrawing the tag removes just this contribution, without a new report.
    hcg.update_node(source, {"tags": ["other"]})
    assert hcg.repair_confidence() >= 1
    assert hcg.get_node(fact)["properties"]["confidence"] == 0.5
    hcg.update_node(source, {"tags": ["source_reliability"]})
    hcg.repair_confidence()
    assert hcg.get_node(fact)["properties"]["confidence"] == pytest.approx(1.8 / 2.8)

    from sophia.hcg_client.relationships import Evidence, Relationship

    claim = Relationship(agent, "RELIABLE_FOR", topic)
    hcg.relationships.apply(
        claim,
        "withdraw",
        Evidence("correction", "withdrawn"),
        expected=hcg.relationships.read(claim),
        life_id=life,
    )
    assert hcg.repair_confidence() >= 1
    assert hcg.get_node(fact)["properties"]["confidence"] == 0.5
    # A new report must also be unattributed while the tagged edge is withdrawn.
    fresh = create(conversation + " fresh")

    def report(tx):
        with hcg.in_transaction(tx):
            return hcg.apply_reports({fresh: True}, conversation_id=conversation)

    assert store.apply_graph_effect(conversation, "after", report) == {
        fresh: pytest.approx(1.5 / 2.5)
    }


def test_repair_crosses_page_boundary_without_fabricating_legacy_reports(
    delivery_graph,
):
    hcg, _, event, _ = delivery_graph
    # No UUID on the oldest records. Include both content and reified claims.
    hcg._execute_query(
        "UNWIND range(0, 259) AS i "
        "CREATE (n:Node {proposal_processing_id:$event, n:i}) "
        "SET n.source = CASE WHEN i % 2 = 0 THEN 'hermes' ELSE 'source-uuid' END, "
        "n.source_service = CASE WHEN i % 2 = 1 THEN 'hermes' END, "
        "n.relation = CASE WHEN i % 2 = 1 THEN 'CALL' END, "
        "n.confidence = CASE WHEN i < 250 THEN 0.8 END",
        {"event": event},
    )
    try:
        assert hcg.repair_confidence() >= 260
        assert hcg.repair_confidence() == 0
        [result] = hcg._execute_query(
            "MATCH (n:Node {proposal_processing_id:$event}) WHERE n.confidence=0.5 "
            "RETURN count(n) AS scored, count(n.extraction_confidence) AS estimates, "
            "count(n.confidence_alpha) AS counted",
            {"event": event},
        )
        assert dict(result) == {"scored": 260, "estimates": 250, "counted": 0}
    finally:
        hcg._execute_query(
            "MATCH (n:Node {proposal_processing_id:$event}) DELETE n", {"event": event}
        )


def test_old_extractor_score_cannot_become_evidence_before_repair(delivery_graph):
    hcg, life, conversation, create = delivery_graph
    a, b = create(conversation + " A"), create(conversation + " B")
    edge = hcg.add_edge(
        a,
        b,
        "RELATED_TO",
        properties={
            "confidence": 0.8,
            "source_service": "hermes",
            "proposal_processing_id": "old",
        },
    )
    milvus = ControlledMilvus()
    milvus.rows["Entity"].update({a: [0.0, 0.0], b: [2.0, 2.0]})
    proposal = report_for(conversation, "first")
    processor = ProposalProcessor(
        hcg, milvus, processing_store=Neo4jProposalProcessingStore(hcg.driver, life)
    )
    processor.process(proposal, processing_id=proposal["proposal_id"])
    props = hcg.get_edge(edge)["properties"]
    assert props["confidence"] == pytest.approx(0.6)
    assert props["extraction_confidence"] == 0.35
    # Even a legacy proposal without a reliable delivery must preserve the claim.
    legacy = proposal_for("legacy", names=(conversation + " A", conversation + " B"))
    assert processor.process(legacy)["stored_edge_ids"] == [edge]
    assert hcg.get_edge(edge)["properties"] == props


def test_ingestion_credits_only_the_exact_existing_membership_before_discovery(
    delivery_graph,
):
    hcg, life, conversation, create = delivery_graph
    a, b, other = (create(conversation + name) for name in (" A", " B", " other"))
    membership = hcg.add_edge(a, b, "IS_A", properties={"placed_by": "name_reuse"})
    milvus = ControlledMilvus()
    milvus.rows["Entity"].update({a: [0.0, 0.0], b: [2.0, 2.0], other: [4.0, 4.0]})
    processor = ProposalProcessor(
        hcg, milvus, processing_store=Neo4jProposalProcessingStore(hcg.driver, life)
    )

    def submit(request, assertion, target=2.0):
        proposal = report_for(
            conversation,
            request,
            assertion,
            names=(
                conversation + " A",
                conversation + (" other" if target == 4.0 else " B"),
            ),
        )
        proposal["proposed_nodes"][-1]["embedding"] = [target, target]
        for edge in proposal["proposed_edges"]:
            edge["relation"] = "IS_A"
        result = processor.process(proposal, processing_id=proposal["proposal_id"])
        assert result["stored_edge_ids"] == []
        assert hcg.get_unique_is_a_edges([a]) == {a: (b, membership)}
        return hcg.get_edge(membership)["properties"]["confidence"]

    assert submit("other parent", "affirmed", 4.0) == 0.6
    assert submit("other parent", "affirmed", 4.0) == 0.6
    assert hcg.get_node(a)["properties"]["confidence"] == pytest.approx(0.6)
    assert hcg.get_node(b)["properties"]["confidence"] == 0.5
    assert submit("confirmed", "affirmed") == pytest.approx(1.7 / 2.5)
    assert submit("contested", "denied") == pytest.approx(0.575)
    assert hcg.get_node(other)["properties"]["confidence"] == pytest.approx(0.6)


def test_concurrent_claims_are_counted_once_even_on_retry(delivery_graph):
    hcg, life, conversation, create = delivery_graph
    a, b = create(conversation + " A"), create(conversation + " B")
    edge = hcg.add_edge(a, b, "RELATED_TO")
    store = Neo4jProposalProcessingStore(hcg.driver, life)
    events = [str(uuid4()) for _ in range(12)]
    for event in events:
        store.begin(event, {"proposal_id": event})

    def submit(index, abort=False):
        def apply(tx):
            with hcg.in_transaction(tx):
                keys = (a, b, edge) if index % 2 else (edge, b, a)
                result = hcg.apply_reports(
                    {key: key != edge or index < 9 for key in keys},
                    conversation_id=conversation,
                )
                if abort:
                    raise RuntimeError("before receipt")
                return result

        return store.apply_graph_effect(events[index], "confidence", apply)

    with pytest.raises(RuntimeError, match="before receipt"):
        submit(0, abort=True)
    assert hcg.get_edge(edge)["properties"]["confidence"] == 0.5
    with ThreadPoolExecutor(max_workers=6) as workers:
        receipts = list(workers.map(submit, list(range(12)) * 2))
    assert receipts[:12] == receipts[12:]
    claim = hcg.get_edge(edge)["properties"]
    assert claim["confidence_unattributed_for"] == 9
    assert claim["confidence_unattributed_against"] == 3
    assert claim["confidence"] == pytest.approx(22 / 38)
    for uuid in (a, b):
        assert hcg.get_node(uuid)["properties"]["confidence_unattributed_for"] == 12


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
    inspected = Neo4jProposalProcessingStore.inspect_step(
        hcg.driver, hcg.database, life, event, "node:1"
    )
    assert inspected == retained.steps["node:1"]
    assert inspected["inspection"]["selected_uuid"] == first
    assert inspected["inspection"]["candidate_count"] == 1
    assert inspected["inspection"]["distance"] == pytest.approx(0.0002)
    step_ids, truncated = Neo4jProposalProcessingStore.inspect_steps(
        hcg.driver, hcg.database, life, event, limit=100
    )
    assert "node:1" in step_ids and not truncated
    assert retained.steps["edge:1"]["action"] == "unresolved"
    assert first != "untrusted-override"
    assert hcg.get_node(first)["properties"]["derivation"] == "imagined"
    assert hcg.get_node(first)["properties"]["experience_role"] == "assistant"
    original = hcg.get_node(first)["properties"]["created"]
    assert hcg.get_edge(edge)["properties"]["derivation"] == "imagined"
    assert hcg.get_edge(edge)["properties"]["extraction_confidence"] == pytest.approx(
        0.35
    )
    assert hcg.get_edge(edge)["properties"]["confidence"] == 0.5
    assert milvus.writes == ["Entity", "Edge"]
    search_count = len(milvus.searches)

    # A restarted processor sees a now-changed vector index. The retained
    # original resolution and context, not a repeated search, decide its writes.
    successor = ProposalProcessor(
        hcg, milvus, processing_store=Neo4jProposalProcessingStore(hcg.driver, life)
    )
    completed = successor.process(
        proposal,
        processing_id=event,
        recognition=lambda *_: pytest.fail("read memory again after partial writes"),
    )
    assert completed["stored_node_ids"] == [first, second]
    assert completed["stored_edge_ids"] == [edge]
    assert completed["resolved_mentions"] == [
        {"index": 0, "name": event + " A", "node_uuid": first},
        {"index": 1, "name": event + " A", "node_uuid": first},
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

    def interrupted_node(**kwargs):
        original_node(**kwargs)
        raise RuntimeError("interrupted node transaction")

    processor = ProposalProcessor(hcg, milvus, processing_store=store)
    with monkeypatch.context() as patch:
        patch.setattr(hcg, "add_node", interrupted_node)
        with pytest.raises(RuntimeError, match="interrupted node"):
            processor.process(proposal, processing_id=event)
    state = store.begin(event, proposal)
    first = state.steps["node:0"]["uuid"]
    assert hcg.get_node(first) is None and "node:0:write" not in state.steps

    original_effect = store.apply_graph_effect

    def lost_node_receipt(processing_id, step, operation):
        result = original_effect(processing_id, step, operation)
        if step == "node:0:write":
            raise RuntimeError("lost node transaction acknowledgement")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(store, "apply_graph_effect", lost_node_receipt)
        with pytest.raises(RuntimeError, match="lost node"):
            processor.process(proposal, processing_id=event)
    state = store.begin(event, proposal)
    original_created = hcg.get_node(first)["properties"]["created"]
    assert hcg.get_node(first)["properties"]["derivation"] == "observed"
    assert state.steps["node:0:write"]["uuid"] == first

    original_edge = hcg.add_edge

    def interrupted_edge(*args, **kwargs):
        result = original_edge(*args, **kwargs)
        if kwargs.get("relation") == "RELATED_TO":
            raise RuntimeError("interrupted edge transaction")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(hcg, "add_edge", interrupted_edge)
        with pytest.raises(RuntimeError, match="interrupted edge"):
            ProposalProcessor(hcg, milvus, processing_store=store).process(
                proposal, processing_id=event
            )
    state = store.begin(event, proposal)
    edge = state.steps["edge:0"]["uuid"]
    assert "edge:0:write" not in state.steps and hcg.get_edge(edge) is None

    def lost_edge_receipt(processing_id, step, operation):
        result = original_effect(processing_id, step, operation)
        if step == "edge:0:write":
            raise RuntimeError("lost edge transaction acknowledgement")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(store, "apply_graph_effect", lost_edge_receipt)
        with pytest.raises(RuntimeError, match="lost edge"):
            processor.process(proposal, processing_id=event)
    assert store.begin(event, proposal).steps["edge:0:write"]["uuid"] == edge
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
    original = store.apply_graph_effect

    def lose_parking_receipt(processing_id, step, operation):
        result = original(processing_id, step, operation)
        if step == "node:0:park":
            raise RuntimeError("lost parking receipt")
        return result

    milvus = ControlledMilvus()
    with monkeypatch.context() as patch:
        patch.setattr(store, "apply_graph_effect", lose_parking_receipt)
        with pytest.raises(RuntimeError, match="lost parking"):
            ProposalProcessor(hcg, milvus, processing_store=store).process(
                proposal, processing_id=event
            )
    state = store.begin(event, proposal)
    node = state.steps["node:0"]["uuid"]
    # Reproduce a legacy incomplete step: the old processor committed the root
    # placement separately, so it could lack a receipt despite the graph write.
    with hcg.driver.session(database="neo4j") as session:
        session.run(
            "MATCH (s:SophiaProposalStep {life_id:$life,processing_id:$event,step:'node:0:park'}) DELETE s",
            life=life,
            event=event,
        ).consume()
    parent = create(event + " refined parent")
    parked = hcg.query_edges_from(node)[0]["target"]
    placement.reparent(
        node,
        parent,
        hcg=hcg,
        children_of={},
        placed_by="parent_resolution",
        parking_root=parked,
    )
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
        assert props["extraction_confidence"] == pytest.approx(0.7)
        assert props["confidence"] == 0.5
        assert first_processor.process(proposal, processing_id=event) == first
        assert hcg.get_edge(edge)["properties"] == props
    finally:
        with hcg.driver.session(database="neo4j") as session:
            session.run(
                "MATCH (p {life_id:$life}) WHERE p:SophiaProposalProcessing OR p:SophiaProposalStep "
                "DETACH DELETE p",
                life=other_life,
            ).consume()


@pytest.mark.parametrize("paused_step", ("node:0:write", "node:0:park", "edge:0:write"))
def test_stale_owner_replaced_between_precheck_and_graph_write(
    delivery_graph, monkeypatch, paused_step
):
    hcg, life, event, _ = delivery_graph
    old = Neo4jExperienceStore(hcg.driver, lease_seconds=30)
    replacement = Neo4jExperienceStore(hcg.driver, lease_seconds=30)
    old.claim(life, "old")
    old_store = Neo4jProposalProcessingStore(
        hcg.driver, life, owned_transaction=lambda op: old.run_owned(life, "old", op)
    )
    proposal = proposal_for(event)
    proposal["document_embedding"] = None
    milvus = ControlledMilvus()
    original = old_store.apply_graph_effect

    def takeover_before_effect(processing_id, step, operation):
        if step == paused_step:
            # The processor's separate ownership precheck has already succeeded.
            # Expire that lease and let a real new owner claim the life before
            # the stale processor executes its intended HCG write.
            with hcg.driver.session(database="neo4j") as session:
                session.run(
                    "MATCH (l:SophiaMemoryLife {life_id:$life}) SET l.lease_until=0",
                    life=life,
                ).consume()
            replacement.claim(life, "replacement")
        return original(processing_id, step, operation)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(old_store, "apply_graph_effect", takeover_before_effect)
            with pytest.raises(OwnershipError):
                ProposalProcessor(
                    hcg,
                    milvus,
                    processing_store=old_store,
                    ownership_check=lambda: old.renew(life, "old"),
                ).process(proposal, processing_id=event)

        new_store = Neo4jProposalProcessingStore(
            hcg.driver,
            life,
            owned_transaction=lambda op: replacement.run_owned(life, "replacement", op),
        )
        state = new_store.begin(event, proposal)
        assert state.result is None and paused_step not in state.steps
        first = state.steps["node:0"]["uuid"]
        if paused_step == "node:0:write":
            assert hcg.get_node(first) is None
        elif paused_step == "node:0:park":
            assert hcg.get_node(first) and not hcg.query_edges_from(first)
        else:
            edge = state.steps["edge:0"]["uuid"]
            assert hcg.get_edge(edge) is None

        result = ProposalProcessor(
            hcg,
            milvus,
            processing_store=new_store,
            ownership_check=lambda: replacement.renew(life, "replacement"),
        ).process(proposal, processing_id=event)
        assert result["stored_node_ids"][0] == first
        assert len(result["stored_edge_ids"]) == 1
        assert new_store.begin(event, proposal).steps[paused_step]
    finally:
        old.release(life, "old")
        replacement.release(life, "replacement")


class RecordingBus:
    def __init__(self):
        self.events = []
        self.fail = False

    def publish(self, channel, event):
        if self.fail:
            raise RuntimeError("broker unavailable")
        self.events.append((channel, event))


def test_completed_graph_resumes_unpublished_notification(delivery_graph, monkeypatch):
    hcg, life, event, _ = delivery_graph
    proposal = proposal_for(event)
    milvus = ControlledMilvus()
    store = Neo4jProposalProcessingStore(hcg.driver, life)
    bus = RecordingBus()
    original_complete = store.complete

    def lost_after_completion(processing_id, result):
        original_complete(processing_id, result)
        raise RuntimeError("crashed before graph notification")

    with monkeypatch.context() as patch:
        patch.setattr(store, "complete", lost_after_completion)
        with pytest.raises(RuntimeError, match="crashed before"):
            ProposalProcessor(
                hcg,
                milvus,
                event_bus=bus,
                processing_store=store,
                require_notification=True,
            ).process(proposal, processing_id=event)
    completed = store.begin(event, proposal).result
    assert completed is not None and not bus.events
    writes = list(milvus.writes)

    # The completed result survives a missing transport and a failed broker
    # publish. Neither failure causes graph or vector work to run again.
    with pytest.raises(ProposalProcessingError, match="transport unavailable"):
        ProposalProcessor(
            hcg, milvus, processing_store=store, require_notification=True
        ).process(proposal, processing_id=event)
    successor = ProposalProcessor(
        hcg,
        milvus,
        event_bus=bus,
        processing_store=Neo4jProposalProcessingStore(hcg.driver, life),
        require_notification=True,
    )
    bus.fail = True
    with pytest.raises(RuntimeError, match="broker unavailable"):
        successor.process(proposal, processing_id=event)
    bus.fail = False
    assert successor.process(proposal, processing_id=event) == completed
    assert successor.process(proposal, processing_id=event) == completed
    assert (
        ProposalProcessor(
            hcg, milvus, processing_store=store, require_notification=True
        ).process(proposal, processing_id=event)
        == completed
    )
    assert milvus.writes == writes
    assert len(bus.events) == 1
    channel, notification = bus.events[0]
    assert channel == "logos:sophia:proposal_processed"
    assert (
        notification["payload"]["affected_node_uuids"] == completed["stored_node_ids"]
    )


def test_taught_claim_answers_after_maintenance_and_recall_adds_no_votes(
    delivery_graph,
):
    """Teach through real intake. Replay, AM recall and graph reads spend no new votes."""
    from datetime import UTC
    from logos_events.language import user_generation
    from sophia.cognition.continuing_memory import ContinuingMemory
    from sophia.cognition.directed_relation_selection import DirectedRelationSelector
    from sophia.cognition.experience import (
        ExperienceDecoder,
        ExperienceEncoder,
        ExperienceKind,
    )
    from sophia.cognition.experience_service import ExperienceCoordinator
    from sophia.cognition.graph_bindings import Neo4jGraphBindingRegistry
    from sophia.cognition.maintenance import RelationshipReview
    from sophia.hcg_client.relationships import Evidence, Relationship
    from sophia.hcg_client.report_store import ReportStore
    from sophia.ingestion.association_delivery import AssociationDelivery
    from sophia.ingestion.association_store import Neo4jAssociationPlanStore
    from sophia.ingestion.conversation_delivery import ConversationDeliveryCoordinator
    from sophia.maintenance.relationship_discovery import RelationshipDiscovery

    h, life, conversation, create = delivery_graph
    item, car, machine = [create(name) for name in ("Ford sedan", "car", "machine")]
    milvus = ControlledMilvus()
    milvus.rows["Entity"].update(
        {item: [0.0, 0.0], car: [2.0, 2.0], machine: [4.0, 4.0]}
    )
    journal = Neo4jExperienceStore(h.driver)
    memory = ContinuingMemory(journal, life)
    try:
        am = ExperienceCoordinator(memory, ExperienceEncoder(), ExperienceDecoder())
        owned = am.run_owned_transaction
        processor = ProposalProcessor(
            h,
            milvus,
            processing_store=Neo4jProposalProcessingStore(
                h.driver, life, owned_transaction=owned
            ),
        )
        intake = ConversationDeliveryCoordinator(
            am,
            processor,
            AssociationDelivery(
                am,
                Neo4jGraphBindingRegistry(h, life, owned_transaction=owned),
                Neo4jAssociationPlanStore(
                    h.driver, life, h.database, owned_transaction=owned
                ),
            ),
        )
        selector = DirectedRelationSelector(h.driver, h.database, am, journal)
        discovery = RelationshipDiscovery(h, life, owned_transaction=owned)
        review = RelationshipReview(h, am)
        claim = Relationship(item, "IS_A", car)
        links = h.relationships

        def observe(request, text):
            now = datetime.now(UTC)
            event = user_observation_id(conversation, request)
            observation = intake.process_message(
                dict(
                    version=1,
                    id=event,
                    event_id=event,
                    kind="experience",
                    experience_kind=ExperienceKind.OBSERVATION.value,
                    conversation_id=conversation,
                    request_id=request,
                    source="hermes",
                    role="user",
                    occurred_at=now,
                    created_at=now,
                    payload={"text": text},
                )
            )
            return observation.receipt, user_generation(conversation, request, now)

        def ask(request):
            basis, generation = observe(request, "What is the Ford sedan?")
            return selector.select(
                anchor_uuid=item,
                relation="IS_A",
                direction="outgoing",
                conversation_id=conversation,
                request_id=request,
                user_generation=generation,
                basis=basis,
            )

        def teach(request, assertion="affirmed"):
            sentence = (
                "The Ford sedan is a car."
                if assertion == "affirmed"
                else "The Ford sedan is not a car."
            )
            basis, generation = observe(request, sentence)
            proposal = report_for(
                conversation, request, assertion, names=("Ford sedan", "car")
            )
            proposal.update(
                raw_text=sentence,
                llm_provider="test",
                model="test",
                generated_at=basis.occurred_at.isoformat(),
            )
            proposal["metadata"]["experience_delivery"].update(
                occurred_at=basis.occurred_at.isoformat(), generation=generation
            )
            for edge in proposal["proposed_edges"]:
                edge["relation"] = "IS_A"
            outcome = intake.process_message({"payload": proposal})
            assert outcome.graph_result["stored_edge_ids"] == []
            return proposal

        assert ask("before").act.kind == "abstain"
        first = teach("report")
        assert links.read(claim) is None
        reports = ReportStore(h).pending(life)
        assert len(reports) == 1 and reports[0].claim == claim
        assert discovery.run([item]) == 1
        taught = links.read(claim)
        assert taught["properties"]["confidence"] == pytest.approx(0.6)
        assert len(links.pending(life)) == 1
        assert not links.pending(life + "-other")
        review.deliver()
        assert not links.pending(life)
        assert len(links.history(taught["id"])) == 1
        assert not links.history(taught["id"])[0].evidence.supporting
        answer = ask("after")
        assert answer.act.kind == "inform"
        assert answer.act.claims[0].object.ref == car
        assert selector.verify_graph_evidence(answer.evidence[0])
        for _ in range(3):
            recalled = review.consult(claim, Evidence("check"))
            assert recalled.supporting == (first["proposal_id"],)
            assert not recalled.opposing
            assert not review.consult(
                Relationship(car, "IS_A", item), Evidence("reverse")
            ).supporting
            assert not review.consult(
                claim, Evidence("original", first["proposal_id"])
            ).supporting
            assert not discovery.run()
            review.deliver()
        assert (
            intake.process_message({"payload": first}).graph_result["stored_edge_ids"]
            == []
        )
        assert links.read(claim) == taught and not discovery.run()
        assert len(links.history(taught["id"])) == 1

        extra = h.add_edge(item, machine, "IS_A")
        other = h.get_edge(extra)
        assert ask("multiple").act.kind == "abstain"
        teach("denial", "denied")
        contested = links.read(claim)
        assert contested["properties"]["confidence"] == pytest.approx(0.5)
        assert discovery.run() == 1
        review.deliver()
        assert not discovery.run()
        assert h.get_edge(extra) == other
        assert links.read(claim)["properties"] == contested["properties"]
        assert [c.operation for c in links.history(taught["id"])] == [
            "assert",
            "challenge",
        ]
        assert h.get_is_a_edges([item])[item] == {car: taught["id"], machine: extra}
    finally:
        memory.close()


@pytest.fixture
def owned_discovery(delivery_graph):
    from sophia.maintenance.relationship_discovery import RelationshipDiscovery

    h, life, _, _ = delivery_graph
    journal = Neo4jExperienceStore(h.driver)
    journal.claim(life, "first")
    try:
        yield RelationshipDiscovery(
            h, life, owned_transaction=lambda op: journal.run_owned(life, "first", op)
        )
    finally:
        journal.release(life, "first")


def test_discovery_takeover_leaves_vote_and_report_for_new_owner(
    delivery_graph, owned_discovery
):
    from sophia.hcg_client.relationships import Relationship
    from sophia.hcg_client.report_store import ReportStore
    from sophia.maintenance.relationship_discovery import RelationshipDiscovery

    h, life, conversation, create = delivery_graph
    child, parent = create("sedan"), create("automobile")
    milvus = ControlledMilvus()
    milvus.rows["Entity"].update({child: [0.0, 0.0], parent: [2.0, 2.0]})
    processor = ProposalProcessor(
        h, milvus, processing_store=Neo4jProposalProcessingStore(h.driver, life)
    )
    proposal = report_for(conversation, "new", names=("sedan", "automobile"))
    for edge in proposal["proposed_edges"]:
        edge["relation"] = "IS_A"
    processor.process(proposal, processing_id=proposal["proposal_id"])
    claim = Relationship(child, "IS_A", parent)
    reports = ReportStore(h)
    pending = reports.pending(life)
    assert len(pending) == 1
    h._execute_query(
        "MATCH (l:SophiaMemoryLife {life_id:$life}) SET l.lease_until=0", {"life": life}
    )
    replacement = Neo4jExperienceStore(h.driver)
    replacement.claim(life, "replacement")
    try:
        with pytest.raises(OwnershipError):
            owned_discovery.run()
        assert reports.pending(life) == pending
        assert h.relationships.read(claim) is None
        new = RelationshipDiscovery(
            h,
            life,
            owned_transaction=lambda op: replacement.run_owned(life, "replacement", op),
        )
        assert new.run() == 1
        assert not reports.pending(life) and not new.run()
        assert h.relationships.read(claim)["properties"]["confidence"] == pytest.approx(
            0.6
        )
        for key in (child, parent):
            assert h.get_node(key)["properties"]["confidence"] == pytest.approx(0.6)
    finally:
        replacement.release(life, "replacement")


def test_pending_objection_and_late_proposal_cannot_create_or_revive_a_claim(
    delivery_graph, owned_discovery
):
    from sophia.hcg_client.relationships import Evidence, Relationship

    h, life, conversation, create = delivery_graph
    child, parent = create("sedan"), create("automobile")
    milvus = ControlledMilvus()
    milvus.rows["Entity"].update({child: [0.0, 0.0], parent: [2.0, 2.0]})
    processor = ProposalProcessor(
        h, milvus, processing_store=Neo4jProposalProcessingStore(h.driver, life)
    )
    discovery = owned_discovery
    claim = Relationship(child, "IS_A", parent)
    links = h.relationships

    def report(request, assertion="affirmed", other=None):
        p = report_for(conversation, request, assertion, names=("sedan", "automobile"))
        for edge in p["proposed_edges"]:
            edge["relation"] = "IS_A"
        if other:
            edge = p["proposed_edges"][-1]
            edge["properties"] = {**edge["properties"], "assertion": other}
        processor.process(p, processing_id=p["proposal_id"])
        return p["proposal_id"]

    report("ambiguous", other="denied")
    report("question", "unasserted")
    report("first", "denied")
    assert discovery.run() == 0
    assert links.read(claim) is None
    source = report("second")
    assert discovery.run() == 2
    current = links.read(claim)
    assert current["properties"]["confidence"] == pytest.approx(0.5)
    key = current["id"]
    assert [c.operation for c in links.history(key)] == ["assert", "challenge"]
    assert links.history(key)[0].evidence.origin == source
    report("before withdrawal")
    links.apply(
        claim,
        "withdraw",
        Evidence("correction", "withdrawn"),
        expected=links.read(claim),
        life_id=life,
    )
    assert not discovery.run()
    assert links.read(claim)["withdrawn"]
    assert not h.get_is_a_edges([child])
    report("denial while withdrawn", "denied")
    assert not discovery.run()
    assert links.read(claim)["withdrawn"]
    report("new source")
    assert discovery.run() == 2
    assert links.read(claim)["id"] == key
    assert not links.read(claim)["withdrawn"]
    assert not discovery.run()
    assert [c.operation for c in links.history(key)] == [
        "assert",
        "challenge",
        "withdraw",
        "assert",
        "challenge",
    ]


def test_new_report_restores_the_exact_withdrawn_relationship_with_its_own_provenance(
    delivery_graph, owned_discovery
):
    from sophia.hcg_client.relationships import Evidence, Relationship

    h, life, conversation, create = delivery_graph
    subject, target = create("pilot"), create("aircraft")
    milvus = ControlledMilvus()
    milvus.rows["Entity"].update({subject: [0.0, 0.0], target: [2.0, 2.0]})
    processor = ProposalProcessor(
        h, milvus, processing_store=Neo4jProposalProcessingStore(h.driver, life)
    )
    discovery = owned_discovery
    claim = Relationship(subject, "RELATED_TO", target)

    def submit(request, assertion):
        proposal = report_for(
            conversation, request, assertion, names=("pilot", "aircraft")
        )
        result = processor.process(proposal, processing_id=proposal["proposal_id"])
        return result["stored_edge_ids"], proposal["proposal_id"]

    keys, _ = submit("deny", "denied")
    key, duplicate = keys
    assert key == duplicate
    first = h.relationships.read(claim)
    assert first["properties"]["assertion"] == "denied"
    assert first["properties"]["confidence"] == pytest.approx(0.4)
    h.relationships.apply(
        claim,
        "withdraw",
        Evidence("correction", "unsupported"),
        expected=first,
        life_id=life,
    )
    assert not submit("question", "unasserted")[0]
    assert discovery.run() == 0
    assert h.relationships.read(claim)["withdrawn"]
    writes, origin = submit("observed", "affirmed")
    assert not writes
    assert discovery.run() == 1
    revived = h.relationships.read(claim)
    assert revived["id"] == key and not revived["withdrawn"]
    assert revived["properties"]["assertion"] == "affirmed"
    assert revived["properties"]["experience_event_id"] == origin
    assert revived["properties"]["confidence"] == pytest.approx(0.5)
    assert [e.operation for e in h.relationships.history(key)] == ["withdraw", "assert"]
    assert discovery.run() == 0
    assert h.relationships.read(claim) == revived
