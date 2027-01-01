"""Direct conversation recall through the real AM encoder, owner and decoder."""

from datetime import UTC, datetime, timedelta

from logos_events.language import (
    assistant_output_id,
    user_generation,
    user_observation_id,
)
import pytest

from sophia.cognition.continuing_memory import ContinuingMemory
from sophia.cognition.experience import Experience, canonical_json
from sophia.ingestion.conversation_delivery import ConversationDeliveryCoordinator
from sophia.ingestion.proposal_recognition import ProposalRecognition
from test_continuing_memory import JournalDouble, coordinator

pytestmark = pytest.mark.unit
START = datetime(2026, 12, 29, tzinfo=UTC)


def speech(turn, text, *, chat="chat", role="user"):
    when = (START + timedelta(seconds=turn)).isoformat()
    request = f"request-{turn}"
    origin = user_observation_id if role == "user" else assistant_output_id
    return {
        "version": 1,
        "id": f"transport-{turn}-{role}",
        "kind": "experience",
        "experience_kind": "observation" if role == "user" else "output",
        "event_id": origin(chat, request),
        "request_id": request,
        "conversation_id": chat,
        "occurred_at": when,
        "created_at": when,
        "source": "hermes",
        "role": role,
        "payload": {
            "text": text,
            "request": {"messages": [{"content": "Hidden history"}]},
        },
    }


def test_proposal_question_uses_only_earlier_speech_and_preserves_admission():
    memory = ContinuingMemory(JournalDouble(), "test-life")
    service = coordinator(memory)
    intake = ConversationDeliveryCoordinator(service, None)
    try:
        prior = intake.process_message(speech(1, "Bronze ledger"))
        intake.process_message(speech(2, "Bronze ledger", chat="elsewhere"))
        intake.process_message(speech(3, "Bronze ledger", role="assistant"))
        intake.process_message(speech(4, "Bronze ledger"))
        intake.process_message(speech(9, "Bronze ledger"))
        receipt = service.admit(
            Experience(
                life_id="test-life",
                event_id="claim",
                kind="proposal",
                source="hermes",
                role="user",
                request_id="request-4",
                conversation_id="chat",
                occurred_at=START + timedelta(seconds=4),
                content_json=canonical_json(
                    {"payload": {"proposed_nodes": [{"name": "Bronze ledger"}]}}
                ),
            )
        )
        ask = ProposalRecognition(service, receipt, "chat", "request-4")
        answer = ask(["Bronze ledger"], [[]])
        assert answer["observations"] == [prior.receipt.event_id]
        assert answer["encounters"] == []
        assert answer["before_sequence"] == receipt.sequence
        assert memory.sequence == receipt.sequence
        assert len(service.readback(receipt).cues) == 0
        intake.process_message(speech(0, "Bronze ledger"))
        assert ask(["Bronze ledger"], [[]]) == answer
        assert ask([], []) == {"status": "no_cue"}
        with pytest.raises(ValueError, match="cutoff"):
            ProposalRecognition(
                service, receipt.model_copy(update={"sequence": 1}), "chat", "request-4"
            )(["Bronze"], [[]])
    finally:
        memory.close()


def test_direct_recall_and_correction_without_graph_survive_restart_and_retry():
    journal = JournalDouble()
    memory = ContinuingMemory(journal, "test-life", checkpoint_interval=2)
    question = speech(4, "Bronze ledger")
    original = speech(1, "Bronze ledger rests in Tokay")
    correction = speech(3, "Bronze ledger moved to Vireo")
    try:
        intake = ConversationDeliveryCoordinator(coordinator(memory), None)
        assert intake.process_message(original).recollection["evidence"] == []
        intake.process_message(speech(2, "Bronze ledger secret", chat="other"))
        intake.process_message(correction)
        result = intake.process_message(question, defer_graph=True)
        assert result.context is result.graph_result is result.language_decision is None
        recall = result.recollection
        assert recall["generation"] == user_generation(
            "chat", "request-4", datetime.fromisoformat(question["occurred_at"])
        )
        assert recall["cue_event_id"] == question["event_id"]
        assert recall["relation"] == "recollection"
        assert recall["evidence_status"] == "unverified"
        assert [q["event_id"] for q in recall["evidence"]] == [
            prior.event_id for prior in result.associations
        ]
        assert {q["text"] for q in recall["evidence"]} == {
            original["payload"]["text"],
            correction["payload"]["text"],
        }
        assert {q["occurred_at"] for q in recall["evidence"]} == {
            original["occurred_at"],
            correction["occurred_at"],
        }
        assert "Hidden history" not in str(recall)
        intake.process_message(speech(5, "Bronze ledger later"))
        assert (
            intake.process_message(speech(6, "Thatch")).recollection["evidence"] == []
        )
    finally:
        memory.close()
    restored = ContinuingMemory(journal, "test-life")
    try:
        retry = ConversationDeliveryCoordinator(coordinator(restored), None)
        assert retry.process_message(question).recollection == recall
        assert restored.sequence == 6
    finally:
        restored.close()


def test_only_prior_canonical_utterances_are_quoted():
    memory = ContinuingMemory(JournalDouble(), "test-life")
    try:
        intake = ConversationDeliveryCoordinator(coordinator(memory), None)
        output = speech(1, "Citrine report", role="assistant")
        assert intake.process_message(output).recollection is None
        other = {**speech(2, "Citrine forged"), "event_id": "other"}
        assert intake.process_message(other).recollection is None
        intake.process_message(speech(3, "Citrine echo", role="assistant"))
        result = intake.process_message(speech(3, "Citrine"))
        assert len(result.associations) == 3
        assert result.recollection["evidence"] == [
            {
                "event_id": output["event_id"],
                "sequence": 1,
                "source": "hermes",
                "role": "assistant",
                "text": "Citrine report",
                "occurred_at": output["occurred_at"],
                "truncated": False,
            }
        ]
    finally:
        memory.close()


def test_late_observation_does_not_quote_future_speech_or_a_blank_excerpt():
    memory = ContinuingMemory(JournalDouble(), "test-life")
    try:
        intake = ConversationDeliveryCoordinator(coordinator(memory), None)
        intake.process_message(speech(1, " " * 1024 + "Flax"))
        intake.process_message(speech(5, "Flax later"))
        result = intake.process_message(speech(2, "Flax"))
        assert len(result.associations) == 2
        assert result.recollection["evidence"] == []
    finally:
        memory.close()


def test_context_generation_and_join_handles_stay_out_of_encoded_provider_material():
    def recorded(token):
        return Experience(
            life_id="life",
            event_id=token,
            conversation_id="chat",
            request_id=token,
            kind="context",
            role="system",
            source="hermes",
            occurred_at=START,
            content_json=canonical_json(
                {
                    "payload": {
                        "provider_request_prepared": True,
                        "am_context_read_status": "hit",
                        "context_generation": token,
                        "am_context_generation": token,
                        "context": [
                            {
                                "kind": "association",
                                "association": {
                                    "cue_event_id": token,
                                    "request_id": token,
                                    "generation": token,
                                    "evidence": [
                                        {
                                            "event_id": token,
                                            "sequence": 1,
                                            "text": "Copper compass",
                                        }
                                    ],
                                },
                            }
                        ],
                    }
                }
            ),
        )

    source = recorded("transport-1")
    material, provenance = source.split_material()
    assert material == recorded("transport-2").split_material()[0]
    assert "transport-1" not in material and "Copper compass" in material
    assert Experience.from_material(material, provenance) == source
    legacy = source.model_copy(
        update={
            "content_json": canonical_json(
                {"payload": {"context_generation": "legacy"}}
            )
        }
    )
    assert "legacy" in legacy.split_material()[0]


def test_quotations_bound_work_and_preserve_the_full_utterance_in_memory():
    memory = ContinuingMemory(JournalDouble(), "test-life")
    try:
        service = coordinator(memory)
        intake = ConversationDeliveryCoordinator(service, None)
        full = "Flax " + "x" * 1018 + "🦉b"
        for turn in range(4):
            intake.process_message(speech(turn, full if turn == 0 else "Flax"))
        result = intake.process_message(speech(5, "Flax"))
        assert len(result.associations) == 4
        assert len(result.recollection["evidence"]) == 3
        assert any(quote["truncated"] for quote in result.recollection["evidence"])
        for quote, earlier in zip(
            result.recollection["evidence"], result.associations[:3], strict=True
        ):
            assert quote["event_id"] == earlier.event_id
            original = service.readback(earlier).experience.utterance()
            assert quote["text"] == original[:1024]
            assert quote["truncated"] == (len(original) > 1024)
    finally:
        memory.close()
