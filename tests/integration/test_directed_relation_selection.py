"""Exact HCG topology selection on explicitly marked disposable Neo4j."""

import os
from datetime import UTC, datetime, timedelta
from uuid import NAMESPACE_URL, uuid4, uuid5

import pytest
from logos_events.language import user_generation, user_observation_id
from neo4j import GraphDatabase

from sophia.cognition.continuing_memory import ContinuingMemory
from sophia.cognition.directed_relation_selection import DirectedRelationSelector
from sophia.cognition.experience import (
    Experience,
    ExperienceDecoder,
    ExperienceEncoder,
    ExperienceKind,
    canonical_json,
)
from sophia.cognition.experience_service import ExperienceCoordinator
from sophia.cognition.experience_store import Neo4jExperienceStore

pytestmark = pytest.mark.integration


@pytest.fixture
def graph():
    variables = (
        "SOPHIA_EXPERIENCE_TEST_URI",
        "SOPHIA_EXPERIENCE_TEST_USER",
        "SOPHIA_EXPERIENCE_TEST_PASSWORD",
        "SOPHIA_EXPERIENCE_TEST_MARKER",
    )
    if not all(os.getenv(name) for name in variables):
        pytest.skip("explicitly marked disposable Neo4j required")
    uri, user, password, marker = (os.environ[name] for name in variables)
    prefix = "directed-selection-" + str(uuid4())
    life = prefix + "-life"
    with GraphDatabase.driver(uri, auth=(user, password)) as driver:
        with driver.session(database="neo4j") as session:
            confirmed = session.run(
                "MATCH (n:SophiaExperienceTestMarker {id:$marker}) RETURN count(n) AS count",
                marker=marker,
            ).single(strict=True)
            assert confirmed["count"] == 1
        try:
            yield driver, prefix, life
        finally:
            with driver.session(database="neo4j") as session:
                session.run(
                    "MATCH (n:Node {directed_test_run:$prefix}) DETACH DELETE n",
                    prefix=prefix,
                ).consume()
                session.run(
                    "MATCH (n {life_id:$life}) WHERE any(label IN labels(n) WHERE "
                    "label IN ['SophiaMemoryLife','SophiaExperienceJournal',"
                    "'SophiaMemoryCheckpoint','SophiaMemoryChunk']) DETACH DELETE n",
                    life=life,
                ).consume()


def test_actual_graph_selection_roles_conflicts_and_immutable_readback(graph):
    driver, prefix, life = graph
    journal = Neo4jExperienceStore(driver)
    memory = ContinuingMemory(journal, life)
    coordinator = ExperienceCoordinator(
        memory, ExperienceEncoder(), ExperienceDecoder()
    )
    selector = DirectedRelationSelector(driver, "neo4j", coordinator, journal)
    conversation = prefix + "-conversation"
    ids = {name: f"{prefix}-{name}" for name in ("A", "B", "C", "D", "E")}
    relation = "ZONED_WITH"
    start = datetime.now(UTC) - timedelta(seconds=60)

    def edge(name, source, target, predicate=relation, **properties):
        with driver.session(database="neo4j") as session:
            session.run(
                "MATCH (s:Node {uuid:$source}), (t:Node {uuid:$target}) "
                "CREATE (e:Node {uuid:$edge, type:'edge', source:$source, target:$target,"
                "relation:$relation, directed_test_run:$prefix}) "
                "SET e += $properties CREATE (e)-[:FROM]->(s), (e)-[:TO]->(t)",
                source=ids[source],
                target=ids[target],
                edge=f"{prefix}-{name}",
                relation=predicate,
                prefix=prefix,
                properties=properties,
            ).consume()

    def observe(request, occurred, text):
        event_id = user_observation_id(conversation, request)
        return coordinator.admit(
            Experience(
                life_id=life,
                event_id=event_id,
                conversation_id=conversation,
                request_id=request,
                source="hermes",
                role="user",
                kind=ExperienceKind.OBSERVATION,
                occurred_at=occurred,
                content_json=canonical_json({"payload": {"text": text}}),
            )
        )

    def query(request, anchor, direction, predicate=relation):
        received = datetime.now(UTC) - timedelta(seconds=1)
        basis = observe(request, received, "Which recorded entity?")
        kwargs = dict(
            anchor_uuid=ids[anchor],
            relation=predicate,
            direction=direction,
            conversation_id=conversation,
            request_id=request,
            user_generation=user_generation(conversation, request, received),
            basis=basis,
        )
        return selector.select(**kwargs), kwargs

    try:
        with driver.session(database="neo4j") as session:
            session.run(
                "UNWIND $nodes AS node CREATE (:Node {uuid:node.uuid, name:node.name,"
                "type:'entity', directed_test_run:$prefix})",
                nodes=[{"uuid": value, "name": name} for name, value in ids.items()],
                prefix=prefix,
            ).consume()
        edge("out", "A", "B")
        edge("in", "C", "A")
        edge("unrelated", "A", "D", "OTHER_RELATION")
        edge("imagined", "A", "E", derivation="imagined")
        edge(
            "question",
            "A",
            "C",
            experience_request_id="out-request",
            experience_conversation_id=conversation,
        )

        outgoing, original = query("out-request", "A", "outgoing")
        assert outgoing.act.kind == "inform"
        claim = outgoing.act.claims[0]
        assert (
            claim.subject.ref,
            claim.predicate.ref,
            claim.object.ref,
            claim.scope,
        ) == (ids["A"], relation, ids["B"], "record")
        assert selector.verify_graph_evidence(outgoing.evidence[0])
        assert not selector.verify_graph_evidence(
            outgoing.evidence[0].model_copy(update={"snapshot_digest": "0" * 64})
        )

        incoming, _ = query("in-request", "A", "incoming")
        assert incoming.act.kind == "inform"
        claim = incoming.act.claims[0]
        assert (claim.subject.ref, claim.object.ref) == (ids["C"], ids["A"])

        missing, _ = query("missing", "B", "outgoing", "UNRECORDED")
        assert (
            missing.act.kind == "abstain"
            and missing.act.reason == "insufficient_evidence"
        )

        # Independently observed earlier source, actual proposal and graph-result
        # journal receipts. The strict edge can be selected only by those exact
        # directed identities; neither a question target nor a shared mention
        # is supplied to the selector.
        earlier = "earlier"
        observed = observe(earlier, start, "C has the recorded route to D.")
        proposal_id = prefix + "-proposal"
        coordinator.admit(
            Experience(
                life_id=life,
                event_id=proposal_id,
                conversation_id=conversation,
                request_id=earlier,
                source="hermes",
                role="user",
                kind=ExperienceKind.PROPOSAL,
                occurred_at=start + timedelta(seconds=1),
                related_event_ids=(observed.event_id,),
                content_json=canonical_json(
                    {
                        "payload": {
                            "proposal_id": proposal_id,
                            "raw_text": "C has the recorded route to D.",
                            "proposed_edges": [
                                {
                                    "source_name": "C",
                                    "target_name": "D",
                                    "relation": "ROUTE_TO",
                                }
                            ],
                        }
                    }
                ),
            )
        )
        annotation_id = str(uuid5(NAMESPACE_URL, f"sophia:graph-result:{proposal_id}"))
        coordinator.admit(
            Experience(
                life_id=life,
                event_id=annotation_id,
                conversation_id=conversation,
                request_id=earlier,
                source="sophia",
                role="graph_annotation",
                kind=ExperienceKind.PROCESSING_RESULT,
                occurred_at=start + timedelta(seconds=2),
                related_event_ids=(proposal_id,),
                content_json=canonical_json(
                    {
                        "proposal_id": proposal_id,
                        "status": "completed",
                        "result": {
                            "stored_edge_ids": [prefix + "-strict"],
                            "resolved_mentions": [
                                {"name": "C", "node_uuid": ids["C"]},
                                {"name": "D", "node_uuid": ids["D"]},
                            ],
                        },
                    }
                ),
            )
        )
        edge(
            "strict",
            "C",
            "D",
            "ROUTE_TO",
            derivation="observed",
            experience_event_id=proposal_id,
            experience_role="user",
            experience_request_id=earlier,
            experience_conversation_id=conversation,
            proposal_processing_life_id=life,
            proposal_processing_id=proposal_id,
            proposal_processing_step="edge:0",
        )
        strict, _ = query("strict-request", "C", "outgoing", "ROUTE_TO")
        assert (
            strict.act.kind == "inform" and strict.act.claims[0].object.ref == ids["D"]
        )
        assert selector.verify_graph_evidence(strict.evidence[0])
        retained = coordinator.readback(strict.basis).experience
        assert set(retained.related_event_ids) >= {
            proposal_id,
            annotation_id,
            observed.event_id,
        }

        # Asking whether a different endpoint is involved supplies no
        # competing answer and leaves the supported route available.
        edge("asked-only", "C", "E", "ROUTE_TO", assertion="unasserted", confidence=0.5)
        after_question, _ = query("after-question", "C", "outgoing", "ROUTE_TO")
        assert after_question.act.kind == "inform"
        assert after_question.act.claims[0].object.ref == ids["D"]
        edge("denied", "B", "E", "ROUTE_TO", assertion="denied", confidence=0.4)
        after_denial, _ = query("after-denial", "B", "outgoing", "ROUTE_TO")
        assert after_denial.act.kind == "abstain"

        # Remove malformed old question record, add a second eligible answer.
        # The original request's retained exact snapshot remains authoritative.
        with driver.session(database="neo4j") as session:
            session.run(
                "MATCH (n:Node {uuid:$id}) DETACH DELETE n", id=prefix + "-question"
            ).consume()
        edge("another", "A", "D")
        ambiguous, _ = query("ambiguous", "A", "outgoing")
        assert (
            ambiguous.act.kind == "abstain"
            and ambiguous.act.reason == "ambiguous_reference"
        )
        assert selector.select(**original) == outgoing

        with driver.session(database="neo4j") as session:
            session.run(
                "MATCH (n:Node {uuid:$id}) DETACH DELETE n", id=prefix + "-out"
            ).consume()
        assert selector.verify_graph_evidence(outgoing.evidence[0])
        assert selector.select(**original) == outgoing

        # Property/structural disagreement is unresolved instead of a wrong
        # direction or an apparently successful empty lookup.
        edge("wrong-structure", "B", "D", "BROKEN")
        with driver.session(database="neo4j") as session:
            session.run(
                "MATCH (n:Node {uuid:$id}) SET n.target=$target",
                id=prefix + "-wrong-structure",
                target=ids["A"],
            ).consume()
        broken, _ = query("broken", "B", "outgoing", "BROKEN")
        assert broken.act.kind == "defer"
    finally:
        memory.close()
