"""Recover proposal graph effects against a marked disposable Neo4j instance."""

from collections import defaultdict
from datetime import datetime
import os
from uuid import uuid4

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
                "name": event + " A",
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
                "source_name": event + " A",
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
    assert hcg.get_edge(edge)["properties"]["confidence"] == pytest.approx(0.35)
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
