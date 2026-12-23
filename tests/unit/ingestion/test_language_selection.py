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
    LanguageDecisionPublication,
    LanguageDecisionPublisher,
)
from sophia.ingestion.association_delivery import GraphProcessingResult, ResolvedMention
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
