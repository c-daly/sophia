"""Contract and coordinator behavior for correlated conversation intake."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
from threading import Event
from unittest.mock import MagicMock
import json

import pytest
from logos_events.language import (
    assistant_output_id,
    user_observation_id,
    user_proposal_id,
)

from sophia.api.models import HermesProposalRequest, ProposedEdge
from sophia.cognition.experience import AdmissionReceipt, ExperienceKind
from sophia.cognition.experience_service import ExperienceCoordinator
from sophia.cognition.experience_store import JournalConflictError
from sophia.cognition.followup_communication import FollowupSelectionResult
from sophia.cognition.language_decisions import InvalidLanguageDecision
from sophia.feedback.proposal_queue import Claim, ProposalQueue
from sophia.feedback.proposal_worker import ProposalWorker
from sophia.ingestion.association_delivery import AssociationDelivery
from sophia.ingestion.conversation_delivery import (
    ConversationDelivery,
    ConversationDeliveryCoordinator,
)
from sophia.ingestion.delivery_errors import ConflictingDelivery, InvalidDelivery
from sophia.ingestion.graph_startup import GraphNotReady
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


def test_state_uses_the_verified_origin_without_duplicate_conversation_metadata():
    message = proposal_message()
    metadata = message["payload"]["metadata"]
    metadata["sophia_voice"] = True
    del metadata["conversation_id"]
    delivery = ConversationDelivery.from_message(message)
    graph = MagicMock()
    projection = {"conversation_id": "conversation-a", "content": {"focus": "owl"}}
    graph.get_node.return_value = {
        "type": "state",
        "properties": {"reply_state": projection},
    }
    processor = ProposalProcessor(hcg_client=graph, milvus_sync=MagicMock())
    (state,) = processor._reply_state(delivery.payload)
    assert state["content"] == {"focus": "owl"}
    projection["conversation_id"] = "conversation-b"
    assert processor._reply_state(delivery.payload) == []
    metadata["conversation_id"] = "conversation-b"
    with pytest.raises(InvalidDelivery, match="conversation disagrees"):
        ConversationDelivery.from_message(message)
    with pytest.raises(InvalidDelivery, match="conversation disagrees"):
        ConversationDelivery.from_proposal(
            HermesProposalRequest.model_validate(message["payload"])
        )
    graph.get_node.reset_mock()
    assert processor._reply_state(message["payload"]) == []
    graph.get_node.assert_not_called()


def query_message():
    message = proposal_message()
    payload = message["payload"]
    origin = payload["metadata"]["experience_delivery"]
    cid, rid = message["conversation_id"], message["request_id"]
    origin["event_id"] = message["event_id"] = payload["proposal_id"] = (
        user_proposal_id(cid, rid)
    )
    origin["related_event_ids"] = message["related_event_ids"] = [
        user_observation_id(cid, rid)
    ]
    payload["query"] = {
        "kind": "relation_lookup",
        "anchor_name": "Owl",
        "relation": "FOLLOWS",
        "direction": "incoming",
    }
    return message


@pytest.mark.parametrize("shared", [False, True])
def test_typed_query_survives_redis_and_direct_delivery(shared):
    message = query_message()
    payload = message["payload"]
    if shared:
        payload["query"] = {"kind": "shared_mention", "cue_names": ["Owl"]}
    queued = ConversationDelivery.from_message(json.loads(json.dumps(message)))
    direct = ConversationDelivery.from_proposal(
        HermesProposalRequest.model_validate(payload)
    )
    assert queued.payload["query"] == direct.payload["query"] == payload["query"]
    assert "language_intent" not in queued.payload["metadata"]
    original = proposal_message()
    original["payload"]["query"] = None
    assert "query" not in ConversationDelivery.from_message(original).payload


@pytest.mark.parametrize(
    "issue",
    [
        "cypher",
        "missing_direction",
        "answer",
        "two_sources",
        "role",
        "edge",
        "wrong_origin",
    ],
)
def test_proposal_query_rejected_before_admission(issue):
    message = query_message()
    payload = message["payload"]
    origin = payload["metadata"]["experience_delivery"]
    if issue == "cypher":
        payload["query"] = "MATCH (n) RETURN n"
    elif issue == "missing_direction":
        del payload["query"]["direction"]
    elif issue == "answer":
        payload["query"]["answer"] = "Wren"
    elif issue == "two_sources":
        payload["metadata"]["language_intent"] = {"query": payload["query"]}
    elif issue == "role":
        origin["role"] = message["role"] = "assistant"
    elif issue == "edge":
        payload["proposed_edges"] = [{"source_name": "Owl", "target_name": "Wren"}]
    elif issue == "wrong_origin":
        origin["related_event_ids"] = message["related_event_ids"] = ["wrong"]
    with pytest.raises(InvalidDelivery):
        ConversationDelivery.from_message(message)


def test_explicit_user_query_cannot_propose_assertion_edges():
    message = proposal_message()
    message["payload"]["metadata"]["language_intent"] = {
        "version": 1,
        "query": {
            "kind": "relation_lookup",
            "anchor_name": "owl",
            "relation": "FOLLOWS",
        },
    }
    message["payload"]["proposed_edges"] = [
        {"source_name": "owl", "target_name": "other", "relation": "FOLLOWS"}
    ]
    with pytest.raises(
        InvalidDelivery, match="explicit query proposal contains assertion edges"
    ):
        ConversationDelivery.from_message(message)


def test_explicit_query_requires_typed_hermes_user_origin():
    payload = proposal_message()["payload"]
    payload["metadata"]["language_intent"] = {
        "version": 1,
        "query": {"kind": "shared_mention", "cue_names": ["owl"]},
    }
    del payload["metadata"]["experience_delivery"]
    with pytest.raises(InvalidDelivery, match="requires a typed origin"):
        ConversationDelivery.from_proposal(
            HermesProposalRequest.model_validate(payload)
        )


def test_terminal_language_selection_failure_does_not_block_graph_delivery(intake):
    coordinator, retained, processor = intake
    selection = MagicMock()
    selection.process.side_effect = InvalidLanguageDecision("unsupported meaning")
    coordinator._language_selection = selection
    outcome = coordinator.process_message(proposal_message())
    assert outcome.graph_result is not None
    assert outcome.language_decision is None
    processor.process.assert_called_once()
    failure = [
        event for event, _ in retained.values() if event.role == "language_selection"
    ]
    assert len(failure) == 1
    assert failure[0].content == {
        "status": "failed",
        "error_type": "InvalidLanguageDecision",
    }


def test_late_raw_observation_can_trigger_followup_without_graph_or_context_republication(
    intake,
):
    coordinator, retained, processor = intake
    selection = MagicMock()
    publication = MagicMock(status="unavailable")
    coordinator._language_selection = selection
    selector = MagicMock()
    considered = FollowupSelectionResult("selected")
    selector.consider_turn.return_value = considered
    coordinator._followup_selector = selector
    origin_id = user_observation_id("conversation-a", "request-a")

    def recover(delivery, associations):
        assert delivery.event_id == origin_id and origin_id in retained
        return publication

    selection.recover_observation.side_effect = recover
    outcome = coordinator.process_message(
        envelope(origin_id, "observation", {"text": "Question"})
    )
    assert outcome.language_decision is publication
    assert outcome.followup_communication == considered
    assert outcome.context is None and outcome.graph_result is None
    processor.process.assert_not_called()
    selection.process.assert_not_called()
    selector.consider_turn.assert_called_once_with("conversation-a", "request-a")


def test_followup_is_considered_after_committed_decision_or_original_output(intake):
    coordinator, retained, processor = intake
    selection = MagicMock()
    publication = MagicMock(status="unavailable")
    selection.process.return_value = publication
    coordinator._language_selection = selection
    selector = MagicMock()
    considered = FollowupSelectionResult("awaiting_output")

    def consider(conversation_id, request_id):
        assert (conversation_id, request_id) == ("conversation-a", "request-a")
        assert "proposal-a" in retained
        assert any(event.role == "graph_annotation" for event, _ in retained.values())
        return considered

    selector.consider_turn.side_effect = consider
    coordinator._followup_selector = selector
    result = coordinator.process_message(proposal_message())
    assert result.language_decision is publication
    assert result.followup_communication is considered
    processor.process.assert_called_once()
    selector.consider_turn.assert_called_once_with("conversation-a", "request-a")

    output_id = assistant_output_id("conversation-a", "request-a")

    def after_output(*args):
        assert output_id in retained
        return FollowupSelectionResult("selected")

    selector.consider_turn.side_effect = after_output
    output = coordinator.process_message(
        envelope(output_id, "output", {"text": "response"}, role="assistant")
    )
    assert output.followup_communication.status == "selected"
    assert selector.consider_turn.call_count == 2

    # A later communication has its own ID and never recurses as the first reply.
    subsequent = coordinator.process_message(
        envelope("later-output", "output", {"text": "later"}, role="assistant")
    )
    assert subsequent.followup_communication is None
    assert selector.consider_turn.call_count == 2


@pytest.fixture
def admission():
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
    return experiences, retained


@pytest.fixture
def intake(admission):
    experiences, retained = admission
    processor = MagicMock(spec=ProposalProcessor)
    processor.process.return_value = {
        "stored_node_ids": ["owl-uuid"],
        "stored_edge_ids": [],
        "resolved_mentions": [{"index": 0, "name": "owl", "node_uuid": "owl-uuid"}],
        "relevant_context": [{"node_uuid": "owl-uuid", "name": "owl"}],
        "processing_completed_at": NOW,
    }
    return ConversationDeliveryCoordinator(experiences, processor), retained, processor


def test_worker_retries_graph_setup_then_advances_to_next_observation(
    admission, intake
):
    experiences, retained = admission
    _, _, processor = intake
    initialize = MagicMock(side_effect=[ConnectionError("Milvus offline"), processor])
    coordinator = ConversationDeliveryCoordinator(
        experiences, None, processor_factory=initialize
    )
    proposal = proposal_message()
    later = envelope("later", "observation", {"text": "A later observation"})
    claims = [Claim(json.dumps(item).encode(), item) for item in (proposal, later)]
    queue = MagicMock(spec=ProposalQueue)
    queue.claim.side_effect = [claims[0], claims[0], claims[1]]
    queue.store_context.return_value = True
    queue.ack.return_value = True
    worker = ProposalWorker(queue, coordinator)

    with pytest.raises(ConnectionError, match="Milvus offline"):
        worker._process_claim()
    assert "proposal-a" in retained
    queue.ack.assert_not_called()
    queue.reject.assert_not_called()
    processor.process.assert_not_called()

    worker._process_claim()
    worker._process_claim()
    assert [call.args[0] for call in queue.ack.call_args_list] == claims
    assert "later" in retained
    assert initialize.call_count == 2
    processor.process.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("recover", [True, False])
async def test_retained_claim_waits_for_setup_or_shutdown(admission, intake, recover):
    experiences, retained = admission
    _, _, processor = intake
    ready = asyncio.Event()
    held = asyncio.Event()
    loop = asyncio.get_running_loop()

    def initialize():
        if not ready.is_set():
            loop.call_soon_threadsafe(held.set)
            raise GraphNotReady(ready)
        return processor

    coordinator = ConversationDeliveryCoordinator(
        experiences, None, processor_factory=initialize
    )
    proposal = proposal_message()
    later = envelope("later", "observation", {"text": "A later observation"})
    claims = [Claim(json.dumps(item).encode(), item) for item in (proposal, later)]
    queue = MagicMock(spec=ProposalQueue)
    queue.claim.side_effect = [claims[0], claims[0], claims[1]]
    queue.store_context.return_value = True
    queue.ack.return_value = True
    worker = ProposalWorker(queue, coordinator)

    active = asyncio.create_task(worker._process_one())
    try:
        await asyncio.wait_for(held.wait(), timeout=2)
        assert list(retained) == ["proposal-a"]
        queue.ack.assert_not_called()
        processor.process.assert_not_called()
        if recover:
            ready.set()
        else:
            worker.stop()
        await asyncio.wait_for(active, timeout=2)
        if recover:
            await worker._process_one()
            await worker._process_one()
            assert [call.args[0] for call in queue.ack.call_args_list] == claims
            assert "later" in retained
            processor.process.assert_called_once()
        else:
            queue.ack.assert_not_called()
            processor.process.assert_not_called()
        queue.reject.assert_not_called()
    finally:
        worker.stop()
        await active


def test_stalled_graph_preserves_admission_order_and_claim_identity(intake):
    coordinator, retained, processor = intake
    proposal = proposal_message()
    admitted = coordinator.process_message(proposal, defer_graph=True)
    assert list(retained) == ["proposal-a"]
    assert admitted.context is None and admitted.graph_result is None
    processor.process.assert_not_called()

    entered = Event()
    release = Event()

    def blocked(payload, *, processing_id, recognition):
        assert recognition.receipt == admitted.receipt
        entered.set()
        assert release.wait(8)
        return processor.process.return_value

    processor.process.side_effect = blocked
    other = envelope("later", "observation", {"text": "Another conversation"})
    other.update(conversation_id="conversation-b", request_id="request-b")
    with ThreadPoolExecutor(max_workers=2) as pool:
        graph = pool.submit(coordinator.process_message, proposal)
        try:
            assert entered.wait(5)
            intake_job = pool.submit(
                coordinator.process_message, other, defer_graph=True
            )
            receipt = intake_job.result(timeout=3).receipt
            assert receipt.sequence == admitted.receipt.sequence + 1
            assert list(retained) == ["proposal-a", "later"]
            assert not graph.done()
        finally:
            release.set()
        complete = graph.result(timeout=5)

    assert complete.receipt == admitted.receipt
    assert complete.context == processor.process.return_value["relevant_context"]
    assert len(retained) == 3
    processor.process.assert_called_once()
    assert processor.process.call_args.args == (proposal["payload"],)
    assert (
        processor.process.call_args.kwargs["processing_id"]
        == admitted.delivery.event_id
    )


def test_association_preparation_does_not_hold_up_new_speech(admission, intake):
    experiences, retained = admission
    _, _, processor = intake
    associations = MagicMock(spec=AssociationDelivery)
    associations.commit.return_value = []
    coordinator = ConversationDeliveryCoordinator(experiences, processor, associations)
    proposal = proposal_message()
    admitted = coordinator.process_message(proposal, defer_graph=True)
    entered, release = Event(), Event()
    plan = object()

    def prepare(receipt, annotation, material, result):
        assert receipt == admitted.receipt
        entered.set()
        assert release.wait(8)
        return plan

    associations.prepare.side_effect = prepare
    later = envelope("later", "observation", {"text": "A newer observation."})
    later["request_id"] = "later-request"
    with ThreadPoolExecutor(max_workers=2) as pool:
        graph = pool.submit(coordinator.process_message, proposal)
        try:
            assert entered.wait(5)
            speech = pool.submit(coordinator.process_message, later, defer_graph=True)
            assert (
                speech.result(timeout=2).receipt.sequence
                == admitted.receipt.sequence + 1
            )
            assert list(retained) == ["proposal-a", "later"]
            assert not graph.done()
            associations.commit.assert_not_called()
        finally:
            release.set()
        assert graph.result(timeout=5).receipt == admitted.receipt
    annotation = associations.prepare.call_args.args[1]
    associations.commit.assert_called_once_with(plan, annotation)
    assert list(retained) == ["proposal-a", "later", annotation.event_id]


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


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("properties", "bad", r"proposed_nodes\[0\]\.properties"),
        ("properties", ["bad"], r"proposed_nodes\[0\]\.properties"),
        ("embedding", "bad", r"proposed_nodes\[0\]\.embedding"),
        ("embedding", [0.1, "bad"], r"proposed_nodes\[0\]\.embedding"),
        ("embedding", [0.1, 1e100], r"proposed_nodes\[0\]\.embedding"),
        ("model", ["bad"], r"proposed_nodes\[0\]\.model"),
    ],
)
@pytest.mark.parametrize("path", ["direct", "versioned", "legacy"])
def test_rejects_malformed_node_fields_before_admission(
    intake, field, value, match, path
):
    coordinator, retained, processor = intake
    message = proposal_message()
    message["payload"]["proposed_nodes"][0][field] = value
    if path == "legacy":
        message = {
            "id": "legacy",
            "payload": message["payload"],
            "conversation_id": "conversation-a",
        }
        del message["payload"]["metadata"]["experience_delivery"]
    with pytest.raises(InvalidDelivery, match=match):
        if path == "direct":
            coordinator.process_proposal(
                HermesProposalRequest.model_validate(message["payload"])
            )
        else:
            coordinator.process_message(message)
    assert not retained
    processor.process.assert_not_called()


@pytest.mark.parametrize("field", ["proposed_nodes", "proposed_edges"])
def test_rejects_inconsistent_embedding_dimensions_before_admission(intake, field):
    coordinator, retained, processor = intake
    message = proposal_message()
    message["payload"][field] = [
        {
            "name": "owl",
            "source_name": "owl",
            "target_name": "tree",
            "embedding": [0.1, 0.2],
        },
        {
            "name": "tree",
            "source_name": "tree",
            "target_name": "owl",
            "embedding": [0.1, 0.2, 0.3],
        },
    ]
    with pytest.raises(
        InvalidDelivery, match=f"{field} embeddings must have consistent dimensions"
    ):
        coordinator.process_message(message)
    assert not retained
    processor.process.assert_not_called()


def test_document_and_edge_validation_are_permanent(intake):
    coordinator, retained, processor = intake
    invalid_document = proposal_message()
    invalid_document["payload"]["document_embedding"]["embedding"] = ["bad"]
    with pytest.raises(InvalidDelivery, match="document_embedding.embedding"):
        coordinator.process_message(invalid_document)
    invalid_edge = proposal_message()
    invalid_edge["payload"]["proposed_edges"] = [
        {"source_name": "owl", "target_name": "tree", "properties": "bad"}
    ]
    with pytest.raises(InvalidDelivery):
        coordinator.process_message(invalid_edge)
    assert not retained
    processor.process.assert_not_called()


@pytest.mark.parametrize("endpoint", ["source_name", "target_name"])
@pytest.mark.parametrize("bad_name", [[], {}, ["owl"], {"name": "owl"}])
@pytest.mark.parametrize("legacy", [False, True])
def test_unhashable_edge_names_rejected_before_admission(
    intake, endpoint, bad_name, legacy
):
    coordinator, retained, processor = intake
    message = proposal_message()
    edge = {"source_name": "owl", "target_name": "tree"}
    edge[endpoint] = bad_name
    message["payload"]["proposed_edges"] = [edge]
    if legacy:
        message = {
            "id": "legacy",
            "payload": message["payload"],
            "conversation_id": "conversation-a",
        }
        del message["payload"]["metadata"]["experience_delivery"]
    with pytest.raises(InvalidDelivery):
        coordinator.process_message(message)
    assert not retained
    processor.process.assert_not_called()


def test_internal_constructed_edge_still_validated_before_admission(intake):
    coordinator, retained, processor = intake
    request = HermesProposalRequest.model_validate(proposal_message()["payload"])
    invalid = ProposedEdge.model_construct(source_name=[], target_name="tree")
    with pytest.warns(UserWarning, match="Pydantic serializer warnings"):
        with pytest.raises(InvalidDelivery, match="source_name must be a string"):
            coordinator.process_proposal(
                request.model_copy(update={"proposed_edges": [invalid]})
            )
    assert not retained
    processor.process.assert_not_called()


def test_legacy_optional_graph_fields_and_unknown_type_hint_are_retained(intake):
    coordinator, retained, processor = intake
    payload = proposal_message()["payload"]
    del payload["metadata"]["experience_delivery"]
    payload["proposed_nodes"] = [
        {"name": "", "properties": None, "embedding": None},
        {"name": "", "embedding": [0.1, 0.2, 0.3]},  # ignored by the graph processor
        {"name": "owl", "type": {"legacy_hint": "unknown"}, "embedding": [0.1, 0.2]},
        {
            "name": "tree",
            "properties": {"labels": ["plant"], "notes": {"seen": True}},
            "embedding": [],
        },
    ]
    payload["proposed_edges"] = [
        {"source_name": "owl", "target_name": "tree", "embedding": [0.1, 0.2]},
        {
            "source_name": "owl",
            "target_name": "entity",
            "relation": "IS_A",
            "embedding": [0.1, 0.2, 0.3],
        },
        {"source_name": "tree", "target_name": "owl"},
    ]
    payload["document_embedding"] = {}
    outcome = coordinator.process_message(
        {"id": "legacy", "payload": payload, "conversation_id": "conversation-a"}
    )
    assert outcome.graph_result is not None and len(retained) == 2
    actual = processor.process.call_args.args[0]
    assert actual["proposed_nodes"][0]["name"] == ""
    assert actual["proposed_nodes"][2]["type"] == {"legacy_hint": "unknown"}
    assert (
        actual["proposed_nodes"][3]["properties"]
        == payload["proposed_nodes"][3]["properties"]
    )


def test_worker_rejects_poison_claim_once_then_advances_fifo(intake):
    coordinator, retained, processor = intake
    bad = proposal_message()
    bad["payload"]["proposed_nodes"][0]["properties"] = "bad"
    good = envelope("next-event", "observation", {"text": "Valid later material"})
    claims = [Claim(json.dumps(message).encode(), message) for message in (bad, good)]
    pending = list(claims)
    queue = MagicMock(spec=ProposalQueue)
    queue.claim.side_effect = lambda **kwargs: pending[0] if pending else None

    def remove(claim, *args):
        assert pending[0] == claim
        pending.pop(0)
        return True

    queue.reject.side_effect = remove
    queue.ack.side_effect = remove
    worker = ProposalWorker(queue, coordinator)
    worker._process_claim()
    assert not retained
    assert pending == [claims[1]]
    queue.reject.assert_called_once_with(
        claims[0], "proposed_nodes[0].properties must be an object"
    )
    queue.ack.assert_not_called()
    worker._process_claim()
    assert not pending
    queue.ack.assert_called_once_with(claims[1])
    assert list(retained) == ["next-event"]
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


def test_backend_type_error_remains_retryable_after_valid_input(intake):
    coordinator, retained, processor = intake
    result = processor.process.return_value
    processor.process.side_effect = [
        TypeError("backend temporarily returned malformed data"),
        result,
    ]
    with pytest.raises(TypeError):
        coordinator.process_message(proposal_message())
    assert any(
        value[0].content.get("status") == "failed" for value in retained.values()
    )
    assert coordinator.process_message(proposal_message()).graph_result == result


def test_invalid_generation_and_nonfinite_payload_rejected():
    with pytest.raises(InvalidDelivery):
        ConversationDelivery.from_message(
            envelope("bad", "observation", {"x": 1}, generation=GENERATION)
        )
    with pytest.raises(InvalidDelivery):
        ConversationDelivery.from_message(
            envelope("bad-float", "observation", {"x": float("inf")})
        )
