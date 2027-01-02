"""Verify explicit origin, grounding, and retry at the selection boundary."""

from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock

import pytest
from logos_events.language import (
    AbstainAct,
    CommunicativeIntent,
    DeferAct,
    RelationIntent,
    first_decision_id,
    user_generation,
    user_observation_id,
    user_proposal_id,
)

from sophia.cognition.directed_relation_selection import (
    DirectedRelationSelection,
    DirectedRelationSelector,
)
from sophia.cognition.experience import (
    AdmissionReceipt,
    Experience,
    ExperienceKind,
    canonical_json,
)
from sophia.cognition.language_decisions import (
    InvalidLanguageDecision,
    LanguageDecisionPublication,
    LanguageDecisionPublisher,
)
from sophia.ingestion.association_delivery import (
    AssociationDelivery,
    GraphProcessingResult,
    ResolvedMention,
    graph_annotation_event_id,
)
from sophia.ingestion.conversation_delivery import ConversationDelivery
from sophia.ingestion.language_selection import LanguageSelection

pytestmark = pytest.mark.unit
LIFE = "life"
CONVERSATION = "conversation"
REQUEST = "request"
NOW = datetime(2026, 12, 23, tzinfo=UTC)
ORIGIN = user_observation_id(CONVERSATION, REQUEST)
GENERATION = user_generation(CONVERSATION, REQUEST, NOW)
INTENT = CommunicativeIntent(
    query=RelationIntent(anchor_name="Meret", relation="FOLLOWS")
)


def receipt(event_id, sequence, occurred_at):
    return AdmissionReceipt(
        life_id=LIFE,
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


def graph(*mentions):
    return GraphProcessingResult(
        stored_node_ids=[],
        stored_edge_ids=[],
        resolved_mentions=mentions,
        relevant_context=[],
        processing_completed_at=NOW.isoformat(),
    )


@pytest.fixture
def setup():
    observed = Experience(
        life_id=LIFE,
        event_id=ORIGIN,
        conversation_id=CONVERSATION,
        request_id=REQUEST,
        kind=ExperienceKind.OBSERVATION,
        source="hermes",
        role="user",
        occurred_at=NOW,
        content_json=canonical_json(
            {
                "payload": {
                    "text": "Whom does Meret follow?",
                    "request": {
                        "metadata": {"language_intent": INTENT.model_dump(mode="json")}
                    },
                },
                "generation": None,
            }
        ),
    )
    publisher = MagicMock(spec=LanguageDecisionPublisher)
    publisher.read_occurrence.return_value = observed, receipt(ORIGIN, 1, NOW)
    publisher.read_decision.return_value = None
    publisher.publish.side_effect = lambda decision: LanguageDecisionPublication(
        receipt(decision.decision_id, 4, decision.decided_at), "published"
    )
    relations = MagicMock(spec=DirectedRelationSelector)
    basis = receipt("snapshot", 3, NOW + timedelta(seconds=2))
    relations.select.return_value = DirectedRelationSelection(
        AbstainAct(reason="insufficient_evidence"), (), basis, basis.occurred_at
    )
    delivery = ConversationDelivery(
        version=1,
        id="transport",
        event_id="proposal",
        kind="proposal",
        experience_kind=ExperienceKind.PROPOSAL,
        conversation_id=CONVERSATION,
        request_id=REQUEST,
        source="hermes",
        role="user",
        occurred_at=NOW + timedelta(seconds=1),
        created_at=NOW,
        related_event_ids=(ORIGIN,),
        generation=GENERATION,
        payload={
            "metadata": {"language_intent": INTENT.model_dump(mode="json")},
            "raw_text": "Whom does Meret follow?",
        },
    )
    return (
        LanguageSelection(publisher, relations),
        publisher,
        relations,
        delivery,
        receipt("annotation", 2, NOW + timedelta(seconds=1)),
    )


def generated_pair(setup):
    _, publisher, relations, delivery, annotation = setup
    observed, entry = publisher.read_occurrence.return_value
    content = observed.content
    content["payload"]["request"]["metadata"] = {"conversation_id": CONVERSATION}
    publisher.read_occurrence.return_value = (
        observed.model_copy(update={"content_json": canonical_json(content)}),
        entry,
    )
    proposal = delivery.model_copy(
        update={
            "event_id": user_proposal_id(CONVERSATION, REQUEST),
            "payload": {
                "raw_text": delivery.payload["raw_text"],
                "query": INTENT.query.model_dump(mode="json"),
            },
        }
    )
    return (
        LanguageSelection(publisher, relations, caller_intents=False),
        publisher,
        relations,
        proposal,
        annotation,
    )


@pytest.mark.parametrize(
    "literal, normalized", [("the Eiffel Tower", "eiffel tower"), ("robots", "robot")]
)
@pytest.mark.parametrize("defect", [None, "offset", "identity", "index"])
def test_generated_query_binds_normalized_node_by_exact_span(
    setup, literal, normalized, defect
):
    service, publisher, relations, proposal, annotation = generated_pair(setup)
    observed, entry = publisher.read_occurrence.return_value
    content = observed.content
    text = f"Whom does {literal} follow?"
    content["payload"]["text"] = proposal.payload["raw_text"] = text
    publisher.read_occurrence.return_value = (
        observed.model_copy(update={"content_json": canonical_json(content)}),
        entry,
    )
    proposal.payload["query"]["anchor_name"] = literal
    proposal.payload["proposed_nodes"] = [
        {
            "name": normalized if defect != "identity" else "unrelated",
            "properties": {
                "start": 11 if defect == "offset" else 10,
                "end": 10 + len(literal),
            },
        }
    ]
    resolved = graph(
        ResolvedMention(
            index=int(defect == "index"), name=normalized, node_uuid="bound"
        )
    )
    service.process(proposal, resolved, annotation, None, False)
    if defect is None:
        assert relations.select.call_args.kwargs["anchor_uuid"] == "bound"
    else:
        relations.select.assert_not_called()


def test_proposal_alone_requests_grounded_lookup_and_retry_uses_prior_decision(setup):
    service, publisher, relations, proposal, annotation = generated_pair(setup)
    resolved = graph(ResolvedMention(index=0, name="meret", node_uuid="bound-id"))
    assert service.process(proposal, resolved, annotation, None, False) is not None
    assert relations.select.call_args.kwargs["anchor_uuid"] == "bound-id"
    assert relations.select.call_args.kwargs["relation"] == "FOLLOWS"
    assert relations.select.call_args.kwargs["direction"] == "outgoing"
    publisher.read_decision.return_value = publisher.publish.call_args.args[0]
    assert service.process(proposal, resolved, annotation, None, False) is not None
    relations.select.assert_called_once()


def test_shared_mention_proposal_uses_association_path(setup):
    service, publisher, relations, proposal, annotation = generated_pair(setup)
    proposal.payload["query"] = {"kind": "shared_mention", "cue_names": ["Meret"]}
    resolved = graph(ResolvedMention(index=0, name="Meret", node_uuid="bound-id"))
    assert service.process(proposal, resolved, annotation, None, False) is not None
    assert publisher.publish.call_args.args[0].act == DeferAct(
        reason="the current associative result is unavailable"
    )
    relations.select.assert_not_called()


@pytest.mark.parametrize(
    "issue",
    ["absent", "forged", "different_request", "intent", "text", "unobserved", "role"],
)
def test_proposal_query_preserves_authorship_and_scope(setup, issue):
    service, publisher, relations, proposal, annotation = generated_pair(setup)
    if issue == "absent":
        del proposal.payload["query"]
    elif issue == "forged":
        proposal.payload["metadata"] = {
            "language_intent": INTENT.model_dump(mode="json")
        }
    elif issue == "different_request":
        proposal = proposal.model_copy(update={"request_id": "other"})
    elif issue == "intent":
        observed, entry = publisher.read_occurrence.return_value
        content = observed.content
        content["payload"]["request"]["metadata"]["language_intent"] = (
            INTENT.model_dump(mode="json")
        )
        publisher.read_occurrence.return_value = (
            observed.model_copy(update={"content_json": canonical_json(content)}),
            entry,
        )
    elif issue == "text":
        proposal.payload["raw_text"] = "Who follows Meret?"
    elif issue == "unobserved":
        publisher.read_occurrence.return_value = None
    else:
        proposal = proposal.model_copy(update={"role": "assistant"})
    assert service.process(proposal, graph(), annotation, None, False) is None
    if issue == "absent":
        publisher.read_occurrence.assert_not_called()
    publisher.publish.assert_not_called()
    relations.select.assert_not_called()


def test_disabling_caller_route_preserves_previous_behavior(setup):
    _, publisher, relations, proposal, annotation = setup
    service = LanguageSelection(publisher, relations, caller_intents=False)
    assert service.process(proposal, graph(), annotation, None, False) is None
    publisher.read_occurrence.assert_not_called()


def test_selects_grounded_identity_and_uses_actual_snapshot_basis(setup):
    service, publisher, relations, delivery, annotation = setup
    assert (
        service.process(
            delivery,
            graph(ResolvedMention(index=0, name="meret", node_uuid="actual-node")),
            annotation,
            None,
            False,
        )
        is not None
    )
    decision = publisher.publish.call_args.args[0]
    assert decision.decision_id == first_decision_id(
        LIFE, CONVERSATION, REQUEST, GENERATION
    )
    assert decision.user_event_id == ORIGIN and decision.based_on_sequence == 3
    assert decision.act == AbstainAct(reason="insufficient_evidence")
    assert relations.select.call_args.kwargs["anchor_uuid"] == "actual-node"
    assert relations.select.call_args.kwargs["relation"] == "FOLLOWS"
    publisher.read_decision.return_value = decision
    relations.select.reset_mock()
    service.process(delivery, graph(), annotation, None, False)
    relations.select.assert_not_called()
    assert publisher.publish.call_args.args[0] == decision


def test_mismatched_intent_or_assistant_never_selects(setup):
    service, publisher, relations, delivery, annotation = setup
    changed = CommunicativeIntent(
        query=RelationIntent(anchor_name="Meret", relation="OWNS")
    )
    corrupted = delivery.model_copy(
        update={
            "payload": {
                "metadata": {"language_intent": changed.model_dump(mode="json")},
                "raw_text": "Whom does Meret follow?",
            }
        }
    )
    assert service.process(corrupted, graph(), annotation, None, False) is None
    assert (
        service.process(
            delivery.model_copy(update={"role": "assistant"}),
            graph(),
            annotation,
            None,
            False,
        )
        is None
    )
    publisher.publish.assert_not_called()
    relations.select.assert_not_called()


def test_modified_text_is_not_the_originating_query(setup):
    service, publisher, relations, delivery, annotation = setup
    changed = delivery.model_copy(
        update={"payload": dict(delivery.payload, raw_text="Meret follows Someone.")}
    )
    assert service.process(changed, graph(), annotation, None, False) is None
    publisher.publish.assert_not_called()
    relations.select.assert_not_called()


@pytest.mark.parametrize(
    "mentions, expected",
    [
        ((), DeferAct(reason="A requested mention could not be grounded.")),
        (
            (
                ResolvedMention(index=0, name="Meret", node_uuid="left"),
                ResolvedMention(index=1, name="meret", node_uuid="right"),
            ),
            AbstainAct(reason="ambiguous_reference"),
        ),
    ],
)
def test_invalid_grounding_stops_selection(setup, mentions, expected):
    service, publisher, relations, delivery, annotation = setup
    service.process(delivery, graph(*mentions), annotation, None, False)
    assert publisher.publish.call_args.args[0].act == expected
    relations.select.assert_not_called()


@pytest.fixture
def late_pair(setup):
    service, publisher, relations, delivery, annotation = setup
    observed, _ = publisher.read_occurrence.return_value
    raw = ConversationDelivery(
        version=1,
        id="raw-transport",
        event_id=observed.event_id,
        kind="experience",
        experience_kind=observed.kind,
        source=observed.source,
        role=observed.role,
        conversation_id=observed.conversation_id,
        request_id=observed.request_id,
        occurred_at=observed.occurred_at,
        created_at=observed.occurred_at,
        payload=observed.content["payload"],
    )
    proposal_id = user_proposal_id(CONVERSATION, REQUEST)
    proposal = Experience(
        life_id=LIFE,
        event_id=proposal_id,
        kind=ExperienceKind.PROPOSAL,
        source=delivery.source,
        role=delivery.role,
        conversation_id=CONVERSATION,
        request_id=REQUEST,
        occurred_at=delivery.occurred_at,
        related_event_ids=(ORIGIN,),
        content_json=canonical_json(
            {"payload": delivery.payload, "generation": GENERATION}
        ),
    )
    graph_id = graph_annotation_event_id(proposal_id)
    graph_material = graph(
        ResolvedMention(index=0, name="Meret", node_uuid="actual-node")
    )
    annotation = Experience(
        life_id=LIFE,
        event_id=graph_id,
        kind=ExperienceKind.PROCESSING_RESULT,
        source="sophia",
        role="graph_annotation",
        conversation_id=CONVERSATION,
        request_id=REQUEST,
        related_event_ids=(proposal_id,),
        occurred_at=NOW,
        produced_at=NOW,
        content_json=canonical_json(
            {
                "status": "completed",
                "proposal_id": proposal_id,
                "result": graph_material.model_dump(mode="json"),
            }
        ),
    )
    entries = {
        proposal_id: (proposal, receipt(proposal_id, 1, proposal.occurred_at)),
        graph_id: (annotation, receipt(graph_id, 2, annotation.occurred_at)),
        ORIGIN: (observed, receipt(ORIGIN, 3, NOW)),
    }
    publisher.read_occurrence.side_effect = entries.get
    later = receipt("snapshot", 4, NOW + timedelta(seconds=5))
    relations.select.return_value = DirectedRelationSelection(
        AbstainAct(reason="insufficient_evidence"), (), later, later.occurred_at
    )
    publisher.publish.side_effect = lambda decision: LanguageDecisionPublication(
        receipt(decision.decision_id, 5, decision.decided_at), "published"
    )
    return service, publisher, relations, raw, entries, proposal_id, graph_id


def test_late_plain_observation_recovers_retained_proposal_query(late_pair):
    _, publisher, relations, raw, entries, proposal_id, _ = late_pair
    service = LanguageSelection(publisher, relations, caller_intents=False)
    for key in (ORIGIN, proposal_id):
        event, entry = entries[key]
        content = event.content
        if key == ORIGIN:
            content["payload"]["request"]["metadata"] = {}
            raw = raw.model_copy(update={"payload": content["payload"]})
        else:
            content["payload"]["metadata"] = {}
            content["payload"]["query"] = INTENT.query.model_dump(mode="json")
        entries[key] = (
            event.model_copy(update={"content_json": canonical_json(content)}),
            entry,
        )
    assert service.recover_observation(raw, None) is not None
    assert relations.select.call_args.kwargs["anchor_uuid"] == "actual-node"


def test_late_observation_recovers_exact_proposal_and_grounding(late_pair):
    service, publisher, relations, raw, entries, _, graph_id = late_pair
    assert service.recover_observation(raw, None) is not None
    selected = publisher.publish.call_args.args[0]
    assert selected.user_event_id == ORIGIN
    assert selected.user_generation == GENERATION
    assert selected.based_on_sequence == 4
    assert selected.decided_at > NOW
    assert relations.select.call_args.kwargs["basis"] == entries[ORIGIN][1]
    assert (
        relations.select.call_args.kwargs["grounding_annotation"]
        == entries[graph_id][1]
    )
    publisher.read_decision.return_value = selected
    relations.select.reset_mock()
    changed_context = MagicMock(spec=AssociationDelivery)
    changed_context.recover_committed.return_value = None
    assert service.recover_observation(raw, changed_context) is not None
    assert publisher.publish.call_args.args[0] == selected
    relations.select.assert_not_called()
    changed_context.recover_committed.assert_not_called()


@pytest.mark.parametrize(
    "defect",
    [
        "no_proposal",
        "no_graph",
        "wrong_scope",
        "changed_text",
        "changed_intent",
        "wrong_association",
    ],
)
def test_late_observation_never_reconstructs_missing_or_conflicting_work(
    late_pair, defect
):
    service, publisher, relations, raw, entries, proposal_id, graph_id = late_pair
    associations = None
    if defect == "no_proposal":
        entries.pop(proposal_id)
    elif defect == "no_graph":
        entries.pop(graph_id)
    elif defect == "wrong_scope":
        proposal, proposal_receipt = entries[proposal_id]
        entries[proposal_id] = (
            proposal.model_copy(update={"conversation_id": "other"}),
            proposal_receipt,
        )
    elif defect in {"changed_text", "changed_intent"}:
        observed, observed_receipt = entries[ORIGIN]
        content = observed.content
        if defect == "changed_text":
            content["payload"]["text"] = "A different question to answer."
        else:
            content["payload"]["request"]["metadata"]["language_intent"]["query"][
                "relation"
            ] = "OWNS"
        entries[ORIGIN] = (
            observed.model_copy(update={"content_json": canonical_json(content)}),
            observed_receipt,
        )
    else:
        associations = MagicMock(spec=AssociationDelivery)
        associations.recover_committed.return_value = None
    assert service.recover_observation(raw, associations) is None
    publisher.publish.assert_not_called()
    relations.select.assert_not_called()


def test_permanent_recovered_snapshot_mismatch_is_a_selection_failure(late_pair):
    service, publisher, relations, raw, _, _, _ = late_pair
    relations.select.side_effect = ValueError("conflicting retained grounding")
    with pytest.raises(
        InvalidLanguageDecision, match="invalid recovered relation selection"
    ):
        service.recover_observation(raw, None)
    publisher.publish.assert_not_called()
