"""Operational delivery evidence reflects observed queue results and is bounded."""

from datetime import UTC, datetime
from unittest.mock import MagicMock

import pytest
from logos_observability.cognition import CognitiveCorrelation, DeliveryDetail

from sophia.cognition.experience import AdmissionReceipt, ExperienceKind
from sophia.operational_inspection import OperationalInspectionRecorder
from sophia.feedback.proposal_queue import Claim, ProposalQueue
from sophia.feedback.proposal_worker import ProposalWorker
from sophia.ingestion.conversation_delivery import ConversationDelivery, DeliveryOutcome

pytestmark = pytest.mark.unit
GENERATION = "00001797868800000000:" + "a" * 64 + ":00"


def test_recorder_retention_and_exact_event_lookup():
    recorder = OperationalInspectionRecorder("life", capacity=2)
    for event in ("first", "second", "third"):
        recorder.record(
            DeliveryDetail(status="acked"),
            "acked",
            CognitiveCorrelation(event_id=event),
        )
    snapshot = recorder.snapshot()
    assert snapshot.dropped_count == 1
    assert [r.correlation.event_id for r in snapshot.records] == ["second", "third"]
    assert recorder.records_for_event("first") == ()
    record = recorder.records_for_event("third")[0]
    assert recorder.get(record.record_id) == record
    assert recorder.get("absent") is None
    assert record.record_id.startswith("delivery-stage:")
    assert record.correlation.life_id == "life"
    assert record.correlation.observed_at is not None
    recorder.record(
        DeliveryDetail(status="claimed"),
        "claimed",
        CognitiveCorrelation(life_id="different"),
    )
    assert recorder.snapshot().records == snapshot.records
    assert recorder.snapshot().dropped_count == 2
    recorder.record(DeliveryDetail(status="claimed"), "claimed", reason="x" * 20_000)
    assert recorder.snapshot().records == snapshot.records
    assert recorder.snapshot().dropped_count == 3


@pytest.fixture
def delivery_parts():
    recorder = OperationalInspectionRecorder("life")
    queue = MagicMock(spec=ProposalQueue)
    coordinator = MagicMock()
    timestamp = datetime(2026, 12, 23, tzinfo=UTC)
    delivery = ConversationDelivery(
        id="transport",
        event_id="event",
        kind="proposal",
        experience_kind=ExperienceKind.PROPOSAL,
        conversation_id="conversation",
        request_id="request",
        source="hermes",
        role="user",
        occurred_at=timestamp,
        produced_at=timestamp,
        created_at=timestamp,
        generation=GENERATION,
        payload={"content": "secret-material"},
    )
    receipt = AdmissionReceipt(
        life_id="life",
        event_id="event",
        sequence=7,
        codec_version="test",
        whole_digest="whole",
        material_digest="material",
        material_members_digest="members",
        cue_members_digest="cues",
        time_digest="time",
        occurred_at=timestamp,
    )
    queue.claim.return_value = Claim(b"secret-raw", delivery.model_dump(mode="json"))
    queue.ack.return_value = True
    queue.store_context.return_value = True
    coordinator.process_message.return_value = DeliveryOutcome(
        delivery=delivery, receipt=receipt, context=[]
    )
    worker = ProposalWorker(
        queue, coordinator, error_backoff=0.001, inspection=recorder
    )
    worker._running = True
    return worker, queue, coordinator, recorder


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("publication", "expected"),
    [
        (True, "store_applied_or_idempotent"),
        (False, "store_refused"),
        (None, "no_context"),
    ],
)
async def test_context_publication_disposition_and_ack(
    delivery_parts, publication, expected
):
    worker, queue, coordinator, recorder = delivery_parts
    if publication is None:
        prior = coordinator.process_message.return_value
        coordinator.process_message.return_value = DeliveryOutcome(
            prior.delivery, prior.receipt
        )
    else:
        queue.store_context.return_value = publication
    await worker._process_one()
    records = recorder.records_for_event("event")
    assert [r.outcome for r in records] == ["claimed", "processed", expected, "acked"]
    assert records[0].availability == "partial"
    context = records[2]
    assert context.detail.kind == "context"
    assert context.detail.generation == GENERATION
    ack = records[3]
    assert ack.detail.kind == "delivery"
    assert ack.detail.context_generation == GENERATION
    assert ack.correlation.sequence == 7
    assert ack.correlation.request_id == "request"
    assert ack.correlation.observed_at is not None
    assert ack.references[0].digest == "whole"
    assert all("secret-" not in r.model_dump_json() for r in records)
    queue.ack.assert_called_once_with(queue.claim.return_value)
    if publication is None:
        queue.store_context.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["store", "ack_refused", "ack_uncertain"])
async def test_delivery_failures_leave_retry_evidence(delivery_parts, failure):
    worker, queue, _, recorder = delivery_parts
    if failure == "store":
        queue.store_context.side_effect = [ConnectionError("secret-error"), True]
        expected = "store_uncertain"
    elif failure == "ack_refused":
        queue.ack.side_effect = [False, True]
        expected = "ack_failed"
    else:
        queue.ack.side_effect = [ConnectionError("secret-error"), True]
        expected = "ack_uncertain"
    await worker._process_one()
    records = recorder.records_for_event("event")
    assert [r.outcome for r in records[-2:]] == [expected, "retry_scheduled"]
    assert records[-1].correlation.sequence == 7
    assert all("secret-" not in r.model_dump_json() for r in records)
    if failure == "store":
        queue.ack.assert_not_called()
    await worker._process_one()
    records = recorder.records_for_event("event")
    assert records[-1].outcome == "acked"
    assert len({r.record_id for r in records}) == len(records)


def test_turn_inspection_reports_bounded_associations_separately_from_context(
    delivery_parts,
):
    worker, _, intake, recorder = delivery_parts
    first = intake.process_message.return_value
    observation = first.delivery.model_copy(
        update={
            "kind": "experience",
            "experience_kind": ExperienceKind.OBSERVATION,
            "generation": None,
            "payload": {"text": "private utterance"},
        }
    )
    related = tuple(
        first.receipt.model_copy(update={"sequence": i, "event_id": f"earlier-{i}"})
        for i in range(1, 6)
    )
    outcome = DeliveryOutcome(observation, first.receipt, associations=related)
    worker._observe_processed(outcome)
    processed = recorder.snapshot().records[-1]
    assert [(r.relation, r.id) for r in processed.references] == [
        ("admitted", "event"),
        ("associated", "earlier-1"),
        ("associated", "earlier-2"),
        ("associated", "earlier-3"),
    ]
    assert "private utterance" not in processed.model_dump_json()
    assert outcome.context is None
