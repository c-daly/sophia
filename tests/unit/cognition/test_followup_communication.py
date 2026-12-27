"""Qualify the follow-up policy against actual retained Cliste material."""

from datetime import timedelta

import pytest
from logos_events.language import AbstainAct, DeferAct, assistant_output_id

from sophia.cognition.continuing_memory import ContinuingMemory
from sophia.cognition.experience import EncodedExperience
from sophia.cognition.followup_communication import FollowupCommunicationSelector
from sophia.cognition.language_decisions import LanguageDecisionPublisher
from sophia.ingestion.conversation_delivery import ConversationDeliveryCoordinator
from test_language_decisions import (
    CONVERSATION,
    DECIDED_AT,
    LIFE,
    OBSERVED_AT,
    REQUEST,
    USER_EVENT,
    InspectableJournal,
    ProjectionDouble,
    coordinator,
    new_decision,
    observation,
)
from test_language_decisions import setup as _language_setup

pytestmark = pytest.mark.unit
OUTPUT_ID = assistant_output_id(CONVERSATION, REQUEST)
decision_setup = _language_setup


def foreground(*, fields=None, related=None, **overrides):
    payload = {
        "text": "A response produced by the ordinary model.",
        "provider": "local",
        "model": "test",
        "result": {"choices": [{"message": {"content": "ordinary response"}}]},
    }
    payload.update(fields or {})
    timestamp = (DECIDED_AT + timedelta(seconds=1)).isoformat()
    return {
        "version": 1,
        "kind": "experience",
        "id": "transport-output",
        "event_id": OUTPUT_ID,
        "conversation_id": CONVERSATION,
        "request_id": REQUEST,
        "experience_kind": "output",
        "source": "hermes",
        "role": "assistant",
        "occurred_at": timestamp,
        "produced_at": timestamp,
        "created_at": timestamp,
        "generation": None,
        "payload": payload,
        "related_event_ids": list(related if related is not None else (USER_EVENT,)),
        **overrides,
    }


@pytest.mark.parametrize("first", ["decision", "output"])
def test_both_arrival_orders_select_once_and_survive_restart(decision_setup, first):
    journal, memory, service, cache, publisher, decision = decision_setup
    selector = FollowupCommunicationSelector(service, publisher)
    intake = ConversationDeliveryCoordinator(service, None, followup_selector=selector)
    message = foreground()
    cache.fail = True  # An expiring or unavailable projection is irrelevant here.
    if first == "decision":
        published = publisher.publish(decision)
        assert selector.consider_turn(CONVERSATION, REQUEST).status == "awaiting_output"
        assert memory.sequence == 3
        outcome = intake.process_message(message)
        selected = outcome.followup_communication
        output_receipt = outcome.receipt
    else:
        outcome = intake.process_message(message)
        output_receipt = outcome.receipt
        assert outcome.followup_communication.status == "awaiting_decision"
        assert memory.sequence == 3
        published = publisher.publish(decision)
        selected = selector.consider_turn(CONVERSATION, REQUEST)

    assert published.status == "unavailable"
    assert selected is not None and selected.status == "selected"
    action, receipt = selected.action, selected.receipt
    assert action is not None and receipt is not None
    assert action.decision == decision
    assert action.decision_sequence == published.receipt.sequence
    assert action.foreground_output_event_id == OUTPUT_ID
    assert action.foreground_output_sequence == output_receipt.sequence
    assert action.based_on_sequence == 4
    assert receipt.sequence == memory.sequence == 5
    retained = service.readback(receipt).experience
    assert retained.role == "followup_communication"
    assert retained.related_event_ids == (USER_EVENT, decision.decision_id, OUTPUT_ID)
    assert retained.content["action_digest"] == action.digest()
    assert (
        service.readback(output_receipt).experience.content["payload"]
        == message["payload"]
    )
    assert selector.read_action(action.action_id) == (action, receipt)
    repeated = intake.process_message(message)
    assert repeated.followup_communication.status == "already_selected"
    assert repeated.followup_communication.action == action
    assert memory.sequence == 5

    memory.close()
    reopened = ContinuingMemory(journal, LIFE)
    try:
        restored_service = coordinator(reopened)
        restored_publisher = LanguageDecisionPublisher(restored_service, journal, cache)
        restored = FollowupCommunicationSelector(restored_service, restored_publisher)
        assert restored.read_action(action.action_id) == (action, receipt)
        retry = restored.consider_turn(CONVERSATION, REQUEST)
        assert retry.status == "already_selected"
        assert retry.action == action and retry.receipt == receipt
        assert reopened.sequence == 5
        assert cache.values == {}
    finally:
        reopened.close()


@pytest.mark.parametrize(
    ("mode", "status", "reason"),
    [
        ("exact", "foreground_consumed", None),
        ("wrong_digest", "withheld", "inconsistent_foreground_decision_reference"),
        ("missing_digest", "withheld", "inconsistent_foreground_decision_reference"),
        ("wrong_decision", "withheld", "inconsistent_foreground_decision_reference"),
        ("missing_link", "withheld", "inconsistent_foreground_decision_reference"),
        ("before_decision", "withheld", "inconsistent_foreground_decision_reference"),
        ("missing_origin", "withheld", "foreground_origin_mismatch"),
        ("malformed_text", "withheld", "invalid_foreground_payload"),
    ],
)
def test_foreground_use_and_inconsistent_references_withhold_action(
    decision_setup, mode, status, reason
):
    _, memory, service, _, publisher, decision = decision_setup
    selector = FollowupCommunicationSelector(service, publisher)
    intake = ConversationDeliveryCoordinator(service, None, followup_selector=selector)
    fields = {
        "language_decision_id": decision.decision_id,
        "language_decision_digest": decision.digest(),
    }
    related = [USER_EVENT, decision.decision_id]
    if mode == "wrong_digest":
        fields["language_decision_digest"] = "f" * 64
    if mode == "missing_digest":
        del fields["language_decision_digest"]
    if mode == "wrong_decision":
        fields["language_decision_id"] = "other"
    if mode == "missing_link":
        related.remove(decision.decision_id)
    if mode == "missing_origin":
        related.remove(USER_EVENT)
    if mode == "malformed_text":
        fields["text"] = ["invalid"]
    message = foreground(fields=fields, related=related)
    if mode == "before_decision":
        assert (
            intake.process_message(message).followup_communication.status
            == "awaiting_decision"
        )
        publisher.publish(decision)
        result = selector.consider_turn(CONVERSATION, REQUEST)
    else:
        publisher.publish(decision)
        result = intake.process_message(message).followup_communication
    assert result.status == status and result.reason == reason
    assert result.action is None and result.receipt is None
    assert memory.sequence == 4


@pytest.mark.parametrize(
    "act", [AbstainAct(reason="insufficient_evidence"), DeferAct(reason="pending")]
)
def test_noninformative_decisions_do_not_select_a_followup(decision_setup, act):
    _, memory, service, _, publisher, decision = decision_setup
    decision = decision.model_copy(update={"act": act})
    publisher.publish(decision)
    selector = FollowupCommunicationSelector(service, publisher)
    intake = ConversationDeliveryCoordinator(service, None, followup_selector=selector)
    result = intake.process_message(foreground()).followup_communication
    assert result.status == "ineligible_decision"
    assert result.action is None and memory.sequence == 4


def test_unrelated_output_and_unavailable_action_ack_keep_exact_scope(
    decision_setup, monkeypatch
):
    _, memory, service, _, publisher, decision = decision_setup
    publisher.publish(decision)
    selector = FollowupCommunicationSelector(service, publisher)
    intake = ConversationDeliveryCoordinator(service, None, followup_selector=selector)
    unrelated = foreground(
        request_id="different",
        event_id=assistant_output_id(CONVERSATION, "different"),
    )
    unrelated_result = intake.process_message(unrelated).followup_communication
    assert unrelated_result.status == "withheld"
    assert unrelated_result.action is None
    assert selector.consider_turn(CONVERSATION, REQUEST).status == "awaiting_output"

    admit = service.admit

    def admit_then_interrupt(experience, cues=None):
        receipt = admit(experience, cues)
        if experience.role == "followup_communication":
            raise ConnectionError("uncertain action admission response")
        return receipt

    monkeypatch.setattr(service, "admit", admit_then_interrupt)
    message = foreground()
    with pytest.raises(ConnectionError, match="uncertain action admission response"):
        intake.process_message(message)
    assert memory.sequence == 6
    monkeypatch.setattr(service, "admit", admit)
    retry = intake.process_message(message).followup_communication
    assert retry.status == "already_selected"
    assert retry.action.decision == decision
    assert retry.receipt.sequence == memory.sequence == 6


def test_disabled_selector_leaves_output_admission_behavior_unchanged(decision_setup):
    _, memory, service, _, publisher, decision = decision_setup
    publisher.publish(decision)
    intake = ConversationDeliveryCoordinator(service, None)
    outcome = intake.process_message(foreground())
    assert outcome.followup_communication is None
    assert memory.sequence == 4


@pytest.mark.parametrize("failure", ["after_append", "before_complete"])
def test_pending_action_recovers_its_original_selection_before_delivery_ack(
    decision_setup, monkeypatch, failure
):
    journal, memory, service, _, publisher, decision = decision_setup
    publisher.publish(decision)
    selector = FollowupCommunicationSelector(service, publisher)
    intake = ConversationDeliveryCoordinator(service, None, followup_selector=selector)
    admit = service.admit

    def interrupt_action(experience, cues=None):
        if experience.role == "followup_communication":
            journal.fail = failure
        return admit(experience, cues)

    monkeypatch.setattr(service, "admit", interrupt_action)
    message = foreground()
    with pytest.raises(ConnectionError, match=failure):
        intake.process_message(message)
    assert len(journal.entries) == 5
    pending = journal.entries[-1]
    assert pending.receipt is None
    recorded = EncodedExperience.from_bytes(pending.payload).experience
    assert recorded.role == "followup_communication"
    assert not memory.available

    # The worker normally fences the owner before retrying an unacknowledged
    # input. Actual continuing-memory replay recovers its appended material,
    # including the original selected_at, without attempting a new selection.
    monkeypatch.setattr(service, "admit", admit)
    intake.ensure_ready()
    assert memory.sequence == 5 and memory.available
    retry = intake.process_message(message).followup_communication
    assert retry.status == "already_selected"
    assert retry.action.action_id == pending.event_id
    assert retry.action.selected_at == recorded.occurred_at
    assert retry.action.digest() == recorded.content["action_digest"]
    assert retry.receipt.sequence == 5
    assert service.readback(retry.receipt).experience == recorded
    assert selector.read_action(pending.event_id) == (retry.action, retry.receipt)
    assert len(journal.entries) == memory.sequence == 5


def test_optional_followup_readback_failure_retries_ordinary_output_without_duplication(
    decision_setup, monkeypatch
):
    journal, memory, service, _, publisher, _ = decision_setup
    selector = FollowupCommunicationSelector(service, publisher)
    intake = ConversationDeliveryCoordinator(service, None, followup_selector=selector)
    readback = service.readback
    attempts = 0

    def interrupt_first_read(receipt):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ConnectionError("temporary retained readback unavailable")
        return readback(receipt)

    monkeypatch.setattr(service, "readback", interrupt_first_read)
    message = foreground()
    with pytest.raises(
        ConnectionError, match="temporary retained readback unavailable"
    ):
        intake.process_message(message)
    retained = journal.entries[-1]
    assert retained.event_id == OUTPUT_ID and retained.receipt is not None
    assert memory.sequence == 3

    intake.ensure_ready()
    outcome = intake.process_message(message)
    assert outcome.followup_communication.status == "awaiting_decision"
    assert outcome.followup_communication.action is None
    assert outcome.receipt.to_bytes() == retained.receipt
    assert memory.sequence == len(journal.entries) == 3


def test_output_admitted_before_origin_can_be_considered_when_evidence_arrives():
    journal = InspectableJournal()
    memory = ContinuingMemory(journal, LIFE)
    try:
        service = coordinator(memory)
        publisher = LanguageDecisionPublisher(
            service, journal, ProjectionDouble(journal)
        )
        selector = FollowupCommunicationSelector(service, publisher)
        intake = ConversationDeliveryCoordinator(
            service, None, followup_selector=selector
        )
        output = intake.process_message(foreground())
        assert output.followup_communication.status == "awaiting_observation"
        support = service.admit(
            observation(
                "earlier",
                "earlier-request",
                "Rivo follows Telic.",
                OBSERVED_AT - timedelta(seconds=10),
            )
        )
        origin = service.admit(
            observation(USER_EVENT, REQUEST, "Whom does Rivo follow?", OBSERVED_AT)
        )
        published = publisher.publish(new_decision(support, origin))
        result = selector.consider_turn(CONVERSATION, REQUEST)
        assert result.status == "selected"
        assert result.action.foreground_output_sequence == output.receipt.sequence == 1
        assert result.action.decision_sequence == published.receipt.sequence == 4
        assert result.receipt.sequence == memory.sequence == 5
    finally:
        memory.close()
