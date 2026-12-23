"""The worker retains claims through failures and acknowledges durable outcomes."""

import asyncio
from datetime import UTC, datetime
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest

from sophia.feedback.proposal_queue import Claim, ProposalQueue
from sophia.feedback.proposal_worker import ProposalWorker
from sophia.ingestion.delivery_errors import InvalidDelivery

pytestmark = pytest.mark.unit
MESSAGE = {"id": "transport", "event_id": "event"}
CLAIM = Claim(b"exact-transport", MESSAGE)
GENERATION = "00001797868800000000:" + "a" * 64 + ":00"


@pytest.fixture
def parts():
    queue = MagicMock(spec=ProposalQueue)
    coordinator = MagicMock()
    queue.claim.return_value = CLAIM
    queue.ack.return_value = True
    queue.reject.return_value = True
    queue.store_context.return_value = True
    coordinator.process_message.return_value = SimpleNamespace(
        delivery=SimpleNamespace(
            event_id="event",
            conversation_id="conversation",
            generation=GENERATION,
            created_at=datetime.now(UTC),
        ),
        context=[{"node_uuid": "node"}],
    )
    worker = ProposalWorker(queue, coordinator, error_backoff=0.001)
    worker._running = True
    return worker, queue, coordinator


@pytest.mark.asyncio
async def test_no_claim_does_not_process(parts):
    worker, queue, coordinator = parts
    queue.claim.return_value = None
    await worker._process_one()
    queue.recover_abandoned.assert_called_once_with()
    coordinator.process_message.assert_not_called()
    queue.ack.assert_not_called()


@pytest.mark.asyncio
async def test_raw_experience_acknowledged_without_context_publication(parts):
    worker, queue, coordinator = parts
    coordinator.process_message.return_value.context = None
    await worker._process_one()
    coordinator.process_message.assert_called_once_with(MESSAGE)
    queue.store_context.assert_not_called()
    queue.ack.assert_called_once_with(CLAIM)


@pytest.mark.asyncio
async def test_empty_context_published_before_claim_ack(parts):
    worker, queue, coordinator = parts
    coordinator.process_message.return_value.context = []
    await worker._process_one()
    assert queue.method_calls == [
        call.recover_abandoned(),
        call.claim(timeout=1),
        call.store_context("conversation", [], 3600, generation=GENERATION),
        call.ack(CLAIM),
    ]


@pytest.mark.asyncio
async def test_claim_error_recovers_and_retries(parts):
    worker, queue, coordinator = parts
    queue.claim.side_effect = [ConnectionError("redis down"), CLAIM]
    await worker._process_one()
    assert worker._failures == 1
    await worker._process_one()
    coordinator.process_message.assert_called_once_with(MESSAGE)
    queue.ack.assert_called_once_with(CLAIM)
    queue.recover_abandoned.assert_called_once()
    assert worker._failures == 0


@pytest.mark.asyncio
async def test_graph_failure_retains_claim_until_retry(parts):
    worker, queue, coordinator = parts
    outcome = coordinator.process_message.return_value
    coordinator.process_message.side_effect = [
        ConnectionError("graph interrupted"),
        outcome,
    ]
    await worker._process_one()
    queue.ack.assert_not_called()
    queue.reject.assert_not_called()
    queue.store_context.assert_not_called()
    await worker._process_one()
    queue.ack.assert_called_once_with(CLAIM)
    coordinator.process_message.assert_has_calls([call(MESSAGE), call(MESSAGE)])


@pytest.mark.asyncio
async def test_lost_acknowledgement_retries_same_claim_and_context(parts):
    worker, queue, coordinator = parts
    queue.ack.side_effect = [ConnectionError("ack interrupted"), True]
    await worker._process_one()
    await worker._process_one()
    coordinator.process_message.assert_has_calls([call(MESSAGE), call(MESSAGE)])
    assert queue.store_context.call_count == 2
    queue.ack.assert_has_calls([call(CLAIM), call(CLAIM)])


@pytest.mark.asyncio
async def test_older_context_is_not_published_but_its_durable_delivery_is_acked(parts):
    worker, queue, coordinator = parts
    queue.store_context.return_value = False
    await worker._process_one()
    queue.ack.assert_called_once_with(CLAIM)


@pytest.mark.asyncio
async def test_malformed_and_conflicting_deliveries_retained_as_dead_letters(parts):
    worker, queue, coordinator = parts
    malformed = Claim(b"not-json", None, "malformed JSON")
    queue.claim.side_effect = [malformed, CLAIM]
    coordinator.process_message.side_effect = InvalidDelivery("conflicting event")
    await worker._process_one()
    await worker._process_one()
    queue.reject.assert_has_calls(
        [call(malformed, "malformed JSON"), call(CLAIM, "conflicting event")]
    )
    queue.ack.assert_not_called()


@pytest.mark.asyncio
async def test_lost_owner_cannot_claim_or_ack(parts):
    worker, queue, coordinator = parts
    coordinator.ensure_ready.side_effect = RuntimeError("writer lost")
    await worker._process_one()
    queue.claim.assert_not_called()
    queue.recover_abandoned.assert_not_called()
    coordinator.ensure_ready.side_effect = [
        None,
        RuntimeError("writer lost after processing"),
    ]
    await worker._process_one()
    coordinator.process_message.assert_called_once_with(MESSAGE)
    queue.ack.assert_not_called()


@pytest.mark.asyncio
async def test_cancellation_finishes_inflight_operation_before_teardown(parts):
    worker, queue, coordinator = parts
    started, finish = Event(), Event()
    outcome = coordinator.process_message.return_value

    def process(message):
        started.set()
        assert finish.wait(5)
        return outcome

    coordinator.process_message.side_effect = process
    task = asyncio.create_task(worker._process_one())
    assert await asyncio.to_thread(started.wait, 5)
    task.cancel()
    await asyncio.sleep(0)
    finish.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    queue.ack.assert_called_once_with(CLAIM)


@pytest.mark.asyncio
async def test_stop_before_start_does_not_claim(parts):
    worker, queue, coordinator = parts
    worker.stop()
    await worker.start()
    queue.claim.assert_not_called()
