"""Ordering, historical reads and failure boundaries for the Redis intake path."""

from concurrent.futures import ThreadPoolExecutor
import json
from threading import Event
from unittest.mock import MagicMock, call

import pytest
from redis.exceptions import RedisError

from sophia.cognition.continuing_memory import ContinuingMemory
from sophia.cognition.experience_store import (
    CorruptExperienceStore,
    JournalConflictError,
    OwnershipError,
)
from sophia.feedback.proposal_queue import Claim, ProposalQueue, SpeechQueue
from sophia.feedback.proposal_worker import ProposalWorker
from sophia.ingestion.conversation_delivery import ConversationDeliveryCoordinator
from test_continuing_memory import JournalDouble, coordinator
from test_conversation_recollection import speech

pytestmark = pytest.mark.unit


def envelope(message):
    return Claim(json.dumps(message).encode(), message)


@pytest.fixture
def pipeline():
    journal = JournalDouble()
    memory = ContinuingMemory(journal, "test-life", checkpoint_interval=2)
    intake = ConversationDeliveryCoordinator(coordinator(memory), None)
    queue = MagicMock(spec=ProposalQueue)
    queue.peek.return_value = []
    try:
        with ThreadPoolExecutor(2) as pool:
            worker = ProposalWorker(
                queue,
                intake,
                graph_queue=MagicMock(spec=ProposalQueue),
                preparation_pool=pool,
            )
            yield worker, memory, journal
    finally:
        memory.close()


def test_second_encode_can_finish_first_but_only_claimed_bytes_commit(
    pipeline, monkeypatch
):
    worker, memory, journal = pipeline
    first, second = [envelope(speech(i, "Bronze ledger")) for i in (1, 2)]
    ready = Event()
    prepare = worker.coordinator.prepare_message
    finished = []

    def reversed_order(message):
        if message == first.message:
            assert ready.wait(5)
        result = prepare(message)
        finished.append(message)
        if message == second.message:
            assert memory.sequence == 0
            ready.set()
        return result

    monkeypatch.setattr(worker.coordinator, "prepare_message", reversed_order)
    worker.queue.peek.side_effect = [[second], []]
    worker._process_delivery(first)
    assert memory.sequence == 1
    worker._process_delivery(second)
    assert finished == [second.message, first.message]
    assert [e.event_id for e in journal.entries] == [
        first.message["event_id"],
        second.message["event_id"],
    ]
    assert worker.queue.handoff_speech.call_args_list == [
        call(first, "chat"),
        call(second, "chat"),
    ]
    worker.queue.ack.assert_not_called()


def test_speculative_errors_and_replaced_hints_have_no_effect(pipeline):
    worker, memory, journal = pipeline
    invalid = envelope({"version": 17})
    stale = envelope(speech(2, "old text"))
    actual = envelope(speech(2, "corrected text"))
    worker.queue.peek.side_effect = [
        [stale, invalid],
        [invalid],
        RedisError("hint lost"),
    ]
    worker._process_delivery(envelope(speech(1, "Bronze ledger")))
    worker._process_delivery(actual)
    worker.queue.reject.assert_not_called()
    assert worker.coordinator.finish_speech(actual.message).receipt.sequence == 2
    worker._process_delivery(invalid)
    worker.queue.reject.assert_called_once()
    assert memory.sequence == len(journal.entries) == 2


def test_hint_outage_and_failed_handoff_retry_the_same_receipt(pipeline, monkeypatch):
    worker, memory, journal = pipeline
    claim = envelope(speech(1, "Bronze ledger"))
    worker.queue.peek.side_effect = RedisError("no hint")
    worker.queue.handoff_speech.side_effect = [False, True]
    with monkeypatch.context() as patch:
        patch.setattr(
            worker.coordinator, "ensure_ready", MagicMock(side_effect=OwnershipError)
        )
        with pytest.raises(OwnershipError):
            worker._process_delivery(claim)
    worker.queue.handoff_speech.assert_not_called()
    with pytest.raises(RuntimeError, match="intake claim"):
        worker._process_delivery(claim)
    worker._process_delivery(claim)
    worker.queue.ack.assert_not_called()
    assert memory.sequence == len(journal.entries) == 1


def test_blocked_recall_allows_new_admission_but_never_quotes_it(pipeline, monkeypatch):
    worker, memory, journal = pipeline
    first = speech(1, "Bronze ledger rests in Tokay")
    question = speech(4, "Bronze ledger")
    for message in (first, question):
        worker._process_delivery(envelope(message))
    expected = worker.coordinator.finish_speech(question)
    assert [q["event_id"] for q in expected.recollection["evidence"]] == [
        first["event_id"]
    ]
    entered, resume = Event(), Event()
    original = memory.associate

    def delayed(*args, **kwargs):
        entered.set()
        assert resume.wait(8)
        return original(*args, **kwargs)

    with ThreadPoolExecutor(2) as pool, monkeypatch.context() as patch:
        patch.setattr(memory, "associate", delayed)
        answer = pool.submit(worker.coordinator.finish_speech, question)
        try:
            assert entered.wait(5)
            # Earlier wall times make the sequence cutoff essential.
            for msg in (
                speech(2, "Bronze ledger"),
                speech(3, "Bronze ledger", chat="other"),
            ):
                pool.submit(worker._process_delivery, envelope(msg)).result(timeout=5)
        finally:
            resume.set()
        assert answer.result() == expected
    assert memory.sequence == 4
    memory.close()
    recovered = ContinuingMemory(journal, "test-life")
    try:
        fresh = ConversationDeliveryCoordinator(coordinator(recovered), None)
        assert fresh.finish_speech(question) == expected
        with pytest.raises(CorruptExperienceStore):
            fresh.finish_speech(speech(4, "altered"))
        with pytest.raises(JournalConflictError):
            fresh.finish_speech(speech(5, "missing"))
        assert recovered.sequence == len(journal.entries) == 4
    finally:
        recovered.close()


def test_speech_requires_a_live_owner_for_publication_and_ack(pipeline, monkeypatch):
    worker, _, _ = pipeline
    claim = envelope(speech(1, "Bronze ledger"))
    worker._process_delivery(claim)
    queue = MagicMock(spec=SpeechQueue)
    speech_worker = ProposalWorker(queue, worker.coordinator)
    fence = MagicMock(side_effect=[OwnershipError, None, OwnershipError])
    monkeypatch.setattr(worker.coordinator, "ensure_ready", fence)
    with pytest.raises(OwnershipError):
        speech_worker._process_speech(claim)
    queue.store_recollection.assert_not_called()
    with pytest.raises(OwnershipError):
        speech_worker._process_speech(claim)
    queue.store_recollection.assert_called_once()
    queue.ack.assert_not_called()


def test_bad_envelopes_on_speech_queue_are_dead_lettered(pipeline):
    worker, memory, _ = pipeline
    queue = MagicMock(spec=SpeechQueue)
    queue.claim.return_value = envelope({"version": 42})
    ProposalWorker(queue, worker.coordinator)._process_claim()
    queue.reject.assert_called_once()
    queue.ack.assert_not_called()
    assert memory.sequence == 0


def test_checkpoint_on_first_idle_or_at_twice_the_interval(pipeline):
    worker, memory, journal = pipeline
    worker.queue.claim.return_value = None
    for i in range(1, 4):
        worker._process_delivery(envelope(speech(i, "one")))
    assert journal.snapshot is None
    worker._process_claim()
    assert journal.snapshot.sequence == 3
    for i in range(4, 8):
        worker._process_delivery(envelope(speech(i, "two")))
    assert journal.snapshot.sequence == memory.sequence == 7
    for i in range(8, 10):
        worker._process_delivery(envelope(speech(i, "three")))
    journal.fail = "after_checkpoint"
    with pytest.raises(ConnectionError):
        worker._process_claim()
    worker._process_claim()
    assert journal.snapshot.sequence == memory.sequence == 9


def test_only_fenced_transactions_replace_standalone_renewals(pipeline, monkeypatch):
    worker, memory, journal = pipeline
    renew = MagicMock(wraps=journal.renew)
    monkeypatch.setattr(journal, "renew", renew)
    prepared = worker.coordinator.prepare_message(speech(1, "Bronze ledger"))
    receipt = worker.coordinator.admit_prepared(prepared).receipt
    # The double checks ownership once in append and once in complete.
    assert renew.call_count == 2
    renew.reset_mock()
    assert memory.run_owned_transaction(lambda tx: tx) is journal
    assert renew.call_count == 1
    renew.reset_mock()
    assert worker.coordinator.admit_prepared(prepared).receipt == receipt
    # A replay still renews explicitly before consulting the old admission.
    assert renew.call_count == 2


@pytest.mark.parametrize("write", ["append", "callback"])
def test_loss_inside_a_fenced_transaction_blocks_effects_and_reads(
    pipeline, monkeypatch, write
):
    worker, memory, journal = pipeline
    callback = MagicMock()
    with monkeypatch.context() as patch:
        patch.setattr(journal, "renew", MagicMock(side_effect=OwnershipError))
        with pytest.raises(OwnershipError):
            if write == "append":
                worker._process_delivery(envelope(speech(1, "Bronze ledger")))
            else:
                memory.run_owned_transaction(callback)
        callback.assert_not_called()
        worker.queue.handoff_speech.assert_not_called()
        assert not journal.entries
        with pytest.raises(OwnershipError):
            _ = memory.sequence
        with pytest.raises(OwnershipError):
            memory.check_readable()
    memory.ensure_ready()
    assert memory.check_readable() == 0
