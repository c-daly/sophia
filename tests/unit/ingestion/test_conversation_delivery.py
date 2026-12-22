"""Contract and coordinator behavior for correlated conversation intake."""

from copy import deepcopy
from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

from sophia.api.models import HermesProposalRequest
from sophia.cognition.experience import AdmissionReceipt, ExperienceKind
from sophia.cognition.experience_service import ExperienceCoordinator
from sophia.cognition.experience_store import JournalConflictError
from sophia.ingestion.conversation_delivery import (
    ConversationDelivery,
    ConversationDeliveryCoordinator,
)
from sophia.ingestion.delivery_errors import ConflictingDelivery, InvalidDelivery
from sophia.ingestion.proposal_processor import ProposalProcessor

pytestmark = pytest.mark.unit
NOW = datetime(2026, 12, 22, tzinfo=timezone.utc).isoformat()
GENERATION = "00001797868800000000:" + "a" * 64 + ":00"


def envelope(
    event_id, experience_kind, payload, *, role="user", generation=None, related=()
):
    return {
        "version": 1,
        "id": f"transport-{event_id}",
        "event_id": event_id,
        "kind": "proposal" if experience_kind == "proposal" else "experience",
        "experience_kind": experience_kind,
        "source": "hermes",
        "role": role,
        "conversation_id": "conversation-a",
        "request_id": "request-a",
        "occurred_at": NOW,
        "produced_at": NOW,
        "related_event_ids": list(related),
        "payload": payload,
        "created_at": NOW,
        "generation": generation,
    }


def proposal_message():
    payload = {
        "proposal_id": "proposal-a",
        "correlation_id": "request-a",
        "source_service": "hermes",
        "llm_provider": "local",
        "model": "model-a",
        "confidence": 0.8,
        "generated_at": NOW,
        "raw_text": "  Owl 🦉\n",
        "proposed_nodes": [{"name": "owl", "embedding": [0.1, 0.2], "model": "dense"}],
        "proposed_edges": [],
        "document_embedding": {
            "embedding": [0.3, 0.4],
            "model": "dense",
            "embedding_id": "doc-a",
        },
        "metadata": {"conversation_id": "conversation-a"},
    }
    message = envelope(
        "proposal-a", "proposal", payload, generation=GENERATION, related=("user-a",)
    )
    origin_keys = (
        "event_id",
        "kind",
        "role",
        "conversation_id",
        "request_id",
        "occurred_at",
        "produced_at",
        "related_event_ids",
        "generation",
    )
    payload["metadata"]["experience_delivery"] = {
        key: message[key] for key in origin_keys
    }
    return message


@pytest.fixture
def intake():
    experiences = MagicMock(spec=ExperienceCoordinator)
    experiences.life_id = "life"
    retained = {}

    def admit(experience):
        if experience.event_id in retained:
            previous, receipt = retained[experience.event_id]
            if previous != experience:
                raise JournalConflictError("conflict")
            return receipt
        receipt = AdmissionReceipt(
            life_id="life",
            event_id=experience.event_id,
            sequence=len(retained) + 1,
            codec_version="cliste-utf8-0.2.0",
            whole_digest="whole",
            material_digest="material",
            material_members_digest="rows",
            cue_members_digest="cues",
            time_digest="time",
            occurred_at=experience.occurred_at,
        )
        retained[experience.event_id] = (experience, receipt)
        return receipt

    experiences.admit.side_effect = admit
    processor = MagicMock(spec=ProposalProcessor)
    processor.process.return_value = {
        "stored_node_ids": ["owl-uuid"],
        "stored_edge_ids": [],
        "resolved_mentions": [{"index": 0, "name": "owl", "node_uuid": "owl-uuid"}],
        "relevant_context": [{"node_uuid": "owl-uuid", "name": "owl"}],
        "processing_completed_at": NOW,
    }
    return ConversationDeliveryCoordinator(experiences, processor), retained, processor


def test_admits_raw_input_context_and_output_independently(intake):
    coordinator, retained, processor = intake
    raw = envelope("user-a", "observation", {"text": "  Owl 🦉\n"})
    context = envelope(
        "context-a",
        "context",
        {"messages": [{"role": "user", "content": "  Owl 🦉\n"}]},
        role="provider_context",
        related=("user-a",),
    )
    reply = envelope(
        "reply-a",
        "output",
        {"text": "\tAn owl.  "},
        role="assistant",
        related=("user-a", "context-a"),
    )
    first = coordinator.process_message(raw)
    assert coordinator.process_message(raw).receipt == first.receipt
    assert coordinator.process_message(context).context is None
    assert coordinator.process_message(reply).context is None
    assert len(retained) == 3
    assert retained["user-a"][0].content["payload"]["text"] == "  Owl 🦉\n"
    assert retained["reply-a"][0].kind == ExperienceKind.OUTPUT
    assert retained["reply-a"][0].related_event_ids == ("user-a", "context-a")
    processor.process.assert_not_called()


def test_proposal_and_annotation_retry_match_direct_path(intake):
    coordinator, retained, processor = intake
    message = proposal_message()
    queued = coordinator.process_message(message)
    direct = coordinator.process_proposal(
        HermesProposalRequest.model_validate(message["payload"])
    )
    assert queued.receipt == direct.receipt
    assert queued.graph_result == direct.graph_result
    assert len(retained) == 2
    accepted = retained["proposal-a"][0]
    node = accepted.content["payload"]["proposed_nodes"][0]
    assert "embedding" not in node
    assert node["embedding_reference"]["dimension"] == 2
    assert accepted.content["payload"]["document_embedding"]["embedding_id"] == "doc-a"
    annotation = next(v[0] for k, v in retained.items() if k != "proposal-a")
    assert annotation.role == "graph_annotation"
    assert annotation.related_event_ids == ("proposal-a",)
    assert (
        annotation.content["result"]["resolved_mentions"][0]["node_uuid"] == "owl-uuid"
    )
    assert queued.context == processor.process.return_value["relevant_context"]
    assert processor.process.call_args.kwargs["processing_id"] == "proposal-a"
    assert processor.process.call_args.args[0]["proposed_nodes"][0]["embedding"] == [
        0.1,
        0.2,
    ]


def test_legacy_queue_and_direct_normalize_identically(intake):
    coordinator, retained, processor = intake
    message = proposal_message()
    payload = message["payload"]
    del payload["metadata"]["experience_delivery"]
    direct = coordinator.process_proposal(HermesProposalRequest.model_validate(payload))
    legacy = coordinator.process_message(
        {"id": "legacy", "payload": payload, "conversation_id": "conversation-a"}
    )
    assert direct.receipt == legacy.receipt
    assert direct.delivery.generation == legacy.delivery.generation
    assert len(retained) == 2


def test_failed_extraction_publishes_empty_generation_but_empty_valid_proposal_can_enrich(
    intake,
):
    coordinator, retained, processor = intake
    failure = envelope(
        "failed",
        "processing_result",
        {"status": "failed", "stage": "extraction"},
        generation=GENERATION,
        related=("user-a",),
    )
    assert coordinator.process_message(failure).context == []
    empty = envelope(
        "empty",
        "processing_result",
        {"status": "empty", "stage": "extraction"},
        related=("user-a",),
    )
    assert coordinator.process_message(empty).context is None
    message = proposal_message()
    message["payload"]["proposed_nodes"] = []
    assert (
        coordinator.process_message(message).context
        == processor.process.return_value["relevant_context"]
    )
    assert len(retained) == 4


def test_rejects_mismatched_versioned_proposal_identity_before_admission(intake):
    coordinator, retained, processor = intake
    message = proposal_message()
    message["conversation_id"] = "other-conversation"
    with pytest.raises(InvalidDelivery, match="identity"):
        coordinator.process_message(message)
    assert not retained
    processor.process.assert_not_called()


def test_conflicting_retry_preserves_original_and_surfaces_failure(intake):
    coordinator, retained, processor = intake
    message = envelope("user-a", "observation", {"text": "original"})
    coordinator.process_message(message)
    different = deepcopy(message)
    different["payload"]["text"] = "different"
    with pytest.raises(ConflictingDelivery):
        coordinator.process_message(different)
    assert retained["user-a"][0].content["payload"]["text"] == "original"


def test_graph_failure_leaves_proposal_and_records_actual_failed_attempt(intake):
    coordinator, retained, processor = intake
    result = processor.process.return_value
    processor.process.side_effect = [ConnectionError("store interrupted"), result]
    with pytest.raises(ConnectionError):
        coordinator.process_message(proposal_message())
    assert len(retained) == 2
    failure = next(v[0] for k, v in retained.items() if k != "proposal-a")
    assert failure.content["status"] == "failed"
    assert failure.kind == ExperienceKind.PROCESSING_RESULT
    outcome = coordinator.process_message(proposal_message())
    assert outcome.context == result["relevant_context"]
    assert len(retained) == 3
    assert (
        len([r for r in retained.values() if r[0].kind == ExperienceKind.PROPOSAL]) == 1
    )


def test_invalid_generation_and_nonfinite_payload_rejected():
    with pytest.raises(InvalidDelivery):
        ConversationDelivery.from_message(
            envelope("bad", "observation", {"x": 1}, generation=GENERATION)
        )
    with pytest.raises(InvalidDelivery):
        ConversationDelivery.from_message(
            envelope("bad-float", "observation", {"x": float("inf")})
        )
