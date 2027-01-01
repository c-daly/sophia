"""Verify production orchestration and replay against real Cliste and Neo4j."""

import os
from datetime import datetime, timezone
from functools import partial
from unittest.mock import MagicMock
from uuid import NAMESPACE_URL, uuid4, uuid5

from logos_events.language import (
    assistant_output_id,
    user_generation,
    user_observation_id,
)
from neo4j import GraphDatabase
import pytest
import torch

from sophia.api.models import HermesProposalRequest
from sophia.cognition.associative_enrichment import (
    AssociationResult,
    GraphAnnotation,
    LegacyAssociationEvidence,
    LegacyAssociationResult,
)
from sophia.cognition.continuing_memory import ContinuingMemory
from sophia.cognition.experience import (
    Experience,
    ExperienceDecoder,
    ExperienceEncoder,
    ExperienceKind,
    canonical_json,
)
from sophia.cognition.experience_service import ExperienceCoordinator
from sophia.cognition.experience_store import (
    CorruptExperienceStore,
    Neo4jExperienceStore,
    chunk_manifest,
    write_chunks,
)
from sophia.cognition.graph_bindings import Neo4jGraphBindingRegistry
from sophia.cognition.inspection import CognitiveInspector
from sophia.hcg_client import HCGClient
from sophia.ingestion.association_delivery import (
    AssociationDelivery,
    graph_bound_annotation_event_id,
)
from sophia.ingestion.proposal_processing_store import Neo4jProposalProcessingStore
from sophia.ingestion.proposal_processor import ProposalProcessor
from sophia.ingestion.association_store import (
    AssociationDeliveryPlan,
    LegacyAssociationDeliveryPlan,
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
                    "SophiaProposalProcessing",
                    "SophiaProposalStep",
                ],
            ).consume()
        for node_uuid in nodes.values():
            hcg.delete_node(node_uuid)
        hcg.close()


class GraphResults:
    """Return actual existing graph identities from a stable processor outcome."""

    def __init__(self, nodes):
        self.nodes = nodes

    def process(self, proposal, *, processing_id, recognition):
        assert recognition.receipt.event_id == processing_id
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


def grounded_proposal(key, place, role="user"):
    request = proposal(key, ["maria", place])
    request.metadata["experience_delivery"] = {
        "kind": "proposal",
        "role": role,
        "event_id": key,
        "conversation_id": "chat",
        "request_id": request.correlation_id,
        "occurred_at": request.generated_at,
        "generation": user_generation(
            "chat", request.correlation_id, datetime.fromisoformat(request.generated_at)
        ),
    }
    return request


@pytest.mark.parametrize(
    "remembered,reverse",
    [
        ("first", False),
        ("second", False),
        ("first", True),
        ("second", True),
        ("conflict", False),
        ("assistant", False),
        ("same-request", False),
        ("stale", False),
        ("other-chat", False),
    ],
)
def test_prewrite_recognition_follows_experience_instead_of_nearest_name(
    graph_life, remembered, reverse
):
    hcg, life, nodes = graph_life
    nodes["other"] = hcg.add_node(name="maria", node_type="entity", source="test")
    first, second = nodes["maria"], nodes["other"]
    expected = first if remembered == "first" else second
    history = dict(nodes)
    memory, experiences, plans, intake = services(hcg, life, history)
    try:
        # Both names have live bindings, so binding presence alone cannot decide.
        encounters = [
            (
                second if expected == first else first,
                "other",
                "madrid" if remembered == "conflict" else "oslo",
                "user",
            ),
            (
                expected,
                "earlier",
                "madrid",
                "assistant" if remembered == "assistant" else "user",
            ),
        ]
        if reverse:
            encounters.reverse()
        for identity, key, place, role in encounters:
            history["maria"] = identity
            intake.process_proposal(grounded_proposal(key, place, role))
        assert plans.load("earlier").annotation.bindings_complete
        if remembered == "stale":
            hcg.update_node(expected, {"cliste_bindings": {}})
        milvus = MagicMock()
        milvus.search_similar.side_effect = [
            [{"uuid": first, "score": 0.01}, {"uuid": second, "score": 0.15}],
            [{"uuid": nodes["madrid"], "score": 0.02}],
        ]
        store = Neo4jProposalProcessingStore(hcg.driver, life)
        current = ConversationDeliveryCoordinator(
            experiences, ProposalProcessor(hcg, milvus, processing_store=store)
        )
        question = proposal(
            "question",
            ["maria", "madrid"],
            conversation="elsewhere" if remembered == "other-chat" else "chat",
        )
        if remembered == "same-request":
            question.correlation_id = "request-earlier"
        for index, item in enumerate(question.proposed_nodes):
            item["embedding"] = [float(index), 0.0]
        result = current.process_proposal(question)
        for uid in result.graph_result["stored_node_ids"]:
            nodes[uid] = uid
        decision = store.inspect_step(
            hcg.driver, hcg.database, life, "question", "node:0"
        )["inspection"]
        if remembered not in ("first", "second"):
            assert decision["recognition"] == "ambiguous"
            assert not decision["supporting_event_ids"]
            (created,) = result.graph_result["stored_node_ids"]
            assert created not in (first, second)
            return
        assert not result.graph_result["stored_node_ids"]
        assert result.graph_result["resolved_mentions"][0]["node_uuid"] == expected
        assert decision["recognition"] == "remembered_together"
        assert decision["supporting_event_ids"] == [
            graph_bound_annotation_event_id("earlier")
        ]
        assert decision["nearest_uuid"] == first
        assert decision["distance"] == (0.01 if expected == first else 0.15)
        assert len(experiences.readback(result.receipt).cues) == 0
        assert current.process_proposal(question).graph_result == result.graph_result
        assert milvus.search_similar.call_count == 2
    finally:
        memory.close()


@pytest.mark.parametrize("names", [[], ["maria"]], ids=["no-graph-cue", "graph-cue"])
def test_direct_turn_association_precedes_and_survives_graph_processing(
    graph_life, names, monkeypatch
):
    graph, life, nodes = graph_life
    memory, experiences, store, intake = services(graph, life, nodes)
    seen = []
    original = experiences.associate

    def record(receipt, *, conversation_id):
        seen.append(receipt.sequence)
        return original(receipt, conversation_id=conversation_id)

    monkeypatch.setattr(experiences, "associate", record)

    def message(token, role, text):
        origin = user_observation_id if role == "user" else assistant_output_id
        return {
            "version": 1,
            "kind": "experience",
            "id": f"transport-{token}",
            "event_id": origin("chat", f"turn-{token}"),
            "conversation_id": "chat",
            "request_id": f"turn-{token}",
            "source": "hermes",
            "role": role,
            "occurred_at": now,
            "created_at": now,
            "experience_kind": "observation" if role == "user" else "output",
            "payload": {"text": text},
        }

    now = datetime.now(timezone.utc).isoformat()
    first = message("first", "user", "Alabaster glows")
    output = message("output", "assistant", "A passing thought")
    later = message("later", "user", "Remember alabaster?")
    try:
        start = intake.process_message(first, defer_graph=True)
        assert not start.associations and start.context is None
        assert start.recollection["evidence"] == []
        silent = intake.process_message(output, defer_graph=True)
        assert silent.context is None and silent.recollection is None
        result = intake.process_message(later, defer_graph=True)
        assert result.associations == (start.receipt,)
        (quote,) = result.recollection["evidence"]
        assert quote["text"] == "Alabaster glows"
        assert quote["event_id"] == first["event_id"]
        assert result.recollection["cue_event_id"] == later["event_id"]
        assert seen == [1, 2, 3]
        assert memory.sequence == 3
        assert result.context is None
        assert result.language_decision is None

        # Independently run the existing grounded path and check the graph outcome.
        request = proposal("separate", names, text="Remember alabaster?")
        graph_result = intake.process_proposal(request)
        assert graph_result.graph_result is not None
        assert store.load(request.proposal_id).result.status == (
            "miss" if names else "no_cue"
        )
        assert seen == [1, 2, 3]
        retained = memory.sequence
        assert intake.process_message(later, defer_graph=True) == result
        assert memory.sequence == retained
    finally:
        memory.close()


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
        assert planned.inspection is not None
        assert planned.inspection.eligible_count == 1
        assert planned.inspection.distinct_extra_count == 1
        assert (
            Neo4jAssociationPlanStore.inspect_plan(
                hcg.driver, hcg.database, life, query.proposal_id
            )
            == planned
        )
        assert (
            planned.result.evidence[0].event_id
            == planned.result.contribution.annotation_event_id
        )

        monkeypatch.setattr(experiences, "admit", original_admit)
        coordinator.process_proposal(later)
    finally:
        memory.close()

    restored, restored_experiences, restored_store, restarted = services(
        hcg, life, nodes
    )
    try:
        result = restarted.process_proposal(query)
        assert restored_store.load(query.proposal_id) == planned
        assert result.context[0]["node_uuid"] == nodes["neighbour"]
        association = result.context[1]
        assert association["node_uuid"] == nodes["madrid"]
        assert association["association"]["evidence"][0]["text"] == first.raw_text
        assert association["association"]["evidence"][0]["role"] == "user"
        inspector = CognitiveInspector(
            Neo4jExperienceStore(hcg.driver, hcg.database),
            restored_experiences,
            association_reader=partial(
                Neo4jAssociationPlanStore.inspect_plan, hcg.driver, hcg.database
            ),
        )
        event_id = str(
            uuid5(NAMESPACE_URL, f"sophia:association-query:{query.proposal_id}")
        )
        actual = inspector.event(life, event_id)
        assert actual is not None and actual.detail.kind == "association"
        assert actual.detail.before_sequence == planned.inspection.before_sequence
        assert (
            actual.detail.eligible_count == 1
            and actual.detail.distinct_extra_count == 1
        )
        assert actual.detail.associated.node_uuid == nodes["madrid"]
        assert actual.detail.candidates is not None
        assert actual.detail.candidates_omitted_count == 0
        assert actual.detail.score_availability == "unavailable"
        selected_candidate = actual.detail.candidates[0]
        assert selected_candidate.disposition == "selected_contribution"
        assert (
            selected_candidate.event_id
            == planned.result.contribution.annotation_event_id
        )
        assert (
            selected_candidate.whole_digest == planned.result.contribution.whole_digest
        )
        assert selected_candidate.extras[0].node_uuid == nodes["madrid"]
        first_page = inspector.interactions(life, "chat", query.correlation_id, None, 2)
        assert [record.detail.kind for record in first_page.records] == [
            "receipt",
            "graph",
        ]
        assert first_page.next_cursor is not None
        # Admit the actual published cached context material as a subsequent
        # provider-stage occurrence. Its graph and association identities
        # should be visible without including the prepared model input.
        restored_experiences.admit(
            Experience(
                life_id=life,
                event_id="cached-context",
                conversation_id="chat",
                request_id=query.correlation_id,
                kind=ExperienceKind.CONTEXT,
                source="hermes",
                role="system",
                occurred_at=datetime.now(timezone.utc),
                related_event_ids=(query.proposal_id,),
                content_json=canonical_json(
                    {
                        "payload": {
                            "provider_request_prepared": True,
                            "context_status": "hit",
                            "context_generation": "actual-context-generation",
                            "context": result.context,
                            "messages": [{"role": "system", "content": "prepared"}],
                        }
                    }
                ),
            )
        )
        second_page = inspector.interactions(
            life, "chat", query.correlation_id, first_page.next_cursor, 2
        )
        assert second_page.high_watermark == first_page.high_watermark
        assert [record.detail.kind for record in second_page.records] == [
            "binding",
            "association",
        ]
        assert second_page.records[-1] == actual
        assert second_page.next_cursor is None
        fresh = inspector.interactions(life, "chat", query.correlation_id, None, 50)
        context = fresh.records[-1]
        assert (
            context.record_id == "cached-context" and context.detail.kind == "context"
        )
        assert context.detail.prepared_input is None
        assert [ref.id for ref in context.detail.hcg_references] == [nodes["neighbour"]]
        assert [
            (ref.id, ref.relation) for ref in context.detail.association_references
        ] == [
            (query.proposal_id, "cached_query_proposal"),
            (event_id, "cached_query"),
            (selected_candidate.event_id, "cached_support"),
        ]
        verified_query = context.detail.association_references[1]
        assert verified_query.life_id == life
        assert verified_query.digest == next(
            ref.digest for ref in actual.references if ref.kind == "retained_whole"
        )
        full_context = inspector.event(life, "cached-context")
        assert full_context.detail.prepared_input is not None
        assert (
            full_context.detail.association_references
            == context.detail.association_references
        )
        count = restored.sequence
        assert restarted.process_proposal(query).context == result.context
        assert restored.sequence == count

        conflict = proposal("conflict", ["maria", "peter"])
        mixed = restarted.process_proposal(conflict).context
        assert len(mixed) == 3
        assert len({item["name"] for item in mixed[1:]}) == 2
        assert restored_store.load(conflict.proposal_id).result.status == "multiple"
        assert restarted.process_proposal(conflict).context == mixed
        mixed_query = str(
            uuid5(NAMESPACE_URL, f"sophia:association-query:{conflict.proposal_id}")
        )
        inspected = inspector.event(life, mixed_query)
        detail = inspected.detail
        assert detail.status == "multiple" and detail.distinct_extra_count == 2
        selected = [
            link
            for link in inspected.references
            if link.relation == "selected_contribution"
        ]
        assert len(selected) == 2 and not detail.evidence_truncated
        interactions = inspector.interactions(
            life, "chat", conflict.correlation_id, None, 50
        )
        assert inspected == next(
            item for item in interactions.records if item.record_id == mixed_query
        )
        for link, name, source in zip(
            selected, ("madrid", "oslo"), (first, later), strict=True
        ):
            group = inspector.event(life, link.id)
            assert group.detail.contribution.text == source.raw_text
            assert group.detail.contribution.event_id == source.proposal_id
            assert group.detail.contribution.whole_digest == link.digest
            (support,) = group.detail.evidence
            assert support.event_id == group.detail.contribution.annotation_event_id
            assert group.correlation.related_event_ids == (support.event_id,)
            assert [
                member.id
                for member in group.references
                if member.relation == "selected_member"
            ] == [nodes[name]]
            assert inspector.event("other-life", link.id) is None
        assert {
            ref.node_uuid
            for candidate in detail.candidates
            if candidate.disposition == "selected_contribution"
            for ref in candidate.extras
        } == {nodes["madrid"], nodes["oslo"]}
        for mention in mixed[1:]:
            reference = inspector._cached_query_reference(
                life,
                "chat",
                conflict.proposal_id,
                mention["node_uuid"],
                restored.sequence + 1,
            )
            assert reference is not None and reference.id == mixed_query
        assert (
            inspector._cached_query_reference(
                life,
                "chat",
                conflict.proposal_id,
                nodes["neighbour"],
                restored.sequence + 1,
            )
            is None
        )

        separate = proposal("separate", ["maria", "peter"], conversation="other")
        assert len(restarted.process_proposal(separate).context) == 1
        assert restored_store.load(separate.proposal_id).result.status == "miss"

        # The original decision and memory remain immutable; an obsolete graph
        # reference cannot be republished as current associated context.
        hcg.update_node(nodes["madrid"], {"name": "changed meaning"})
        count = restored.sequence
        assert len(restarted.process_proposal(query).context) == 1
        assert restored_store.load(query.proposal_id) == planned
        assert len(restarted.process_proposal(conflict).context) == 1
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


def test_recovers_unversioned_compact_plan(graph_life):
    hcg, life, nodes = graph_life
    memory, experiences, store, _ = services(hcg, life, nodes)
    try:
        plan = AssociationDeliveryPlan(
            input_digest="input",
            prepared_at=datetime.now(timezone.utc),
            annotation=GraphAnnotation(
                proposal_event_id="unversioned-compact",
                proposal={},
                graph_result={},
                bindings=(),
                bindings_complete=True,
            ),
            result=AssociationResult(status="no_cue", cues=()),
        )
        payload = canonical_json(
            plan.model_dump(mode="json", exclude={"version"})
        ).encode()

        def persist(tx):
            tx.run(
                "CREATE (p:SophiaAssociationDelivery {life_id:$life,proposal_id:$id}) "
                "SET p += $manifest",
                life=life,
                id=plan.annotation.proposal_event_id,
                manifest=chunk_manifest(payload, "payload"),
            ).consume()
            write_chunks(
                tx, life, "association:unversioned-compact", "payload", payload
            )

        experiences.run_owned_transaction(persist)
        assert store.load("unversioned-compact") == plan
        assert store.save("unversioned-compact", plan) == plan
    finally:
        memory.close()


def test_recovers_unversioned_full_result_without_changing_its_query_event(
    graph_life, monkeypatch
):
    hcg, life, nodes = graph_life
    first = proposal(
        "legacy-source", ["maria", "peter", "madrid"], text="Prior exact material."
    )
    query = proposal("legacy-query", ["maria", "peter"])
    memory, experiences, store, coordinator = services(hcg, life, nodes)
    try:
        coordinator.process_proposal(first)
        registry = Neo4jGraphBindingRegistry(
            hcg, life, owned_transaction=experiences.run_owned_transaction
        )

        def save_old_plan(proposal_id, compact):
            # Reconstruct the exact previous prepared schema from the original
            # decoded occurrences, then store it as the previous writer did.
            matches = experiences.recall(
                torch.stack([registry.read(ref).cue for ref in compact.result.cues])
            )
            by_id = {match.experience.event_id: match for match in matches}
            full = LegacyAssociationResult(
                status=compact.result.status,
                cues=compact.result.cues,
                associated=compact.result.associated,
                evidence=tuple(
                    LegacyAssociationEvidence(
                        experience=by_id[reference.event_id].experience,
                        sequence=reference.sequence,
                        whole_digest=reference.whole_digest,
                    )
                    for reference in compact.result.evidence
                ),
                matched_count=compact.result.matched_count,
                reason=compact.result.reason,
            )
            old = LegacyAssociationDeliveryPlan(
                input_digest=compact.input_digest,
                prepared_at=compact.prepared_at,
                annotation=compact.annotation,
                result=full,
            )
            payload = canonical_json(
                old.model_dump(mode="json", exclude={"version"})
            ).encode()

            def persist(tx):
                tx.run(
                    "CREATE (p:SophiaAssociationDelivery {life_id:$life,proposal_id:$id}) "
                    "SET p += $manifest",
                    life=life,
                    id=proposal_id,
                    manifest=chunk_manifest(payload, "payload"),
                ).consume()
                write_chunks(tx, life, f"association:{proposal_id}", "payload", payload)

            experiences.run_owned_transaction(persist)
            return old

        original_save = store.save
        original_admit = experiences.admit
        monkeypatch.setattr(store, "save", save_old_plan)

        def interrupt(experience, cues=None):
            if (
                experience.role == "association_query"
                and experience.request_id == query.correlation_id
            ):
                raise RuntimeError("interrupted legacy query admission")
            return original_admit(experience, cues)

        monkeypatch.setattr(experiences, "admit", interrupt)
        with pytest.raises(RuntimeError, match="interrupted legacy"):
            coordinator.process_proposal(query)
        historical = store.load(query.proposal_id)
        assert isinstance(historical, LegacyAssociationDeliveryPlan)
        assert historical.result.status == "accepted"
        monkeypatch.setattr(store, "save", original_save)
        monkeypatch.setattr(experiences, "admit", original_admit)
    finally:
        memory.close()

    restored, _, restored_store, restarted = services(hcg, life, nodes)
    try:
        assert restored_store.load(query.proposal_id) == historical
        outcome = restarted.process_proposal(query)
        assert (
            outcome.context[1]["association"]["evidence"][0]["text"] == first.raw_text
        )
        assert "supporting_count" not in outcome.context[1]["association"]
        count = restored.sequence
        # Replay the already-admitted query event with precisely the old body.
        assert restarted.process_proposal(query).context == outcome.context
        assert restored.sequence == count
        assert restored_store.load(query.proposal_id) == historical
    finally:
        restored.close()
