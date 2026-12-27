"""Unit tests for exact Redis proposal transport and cache calls."""

import base64
import json
from unittest.mock import MagicMock, patch

import pytest

from logos_config import RedisConfig
from sophia.feedback.proposal_queue import Claim, ProposalQueue


@pytest.fixture
def mock_redis() -> MagicMock:
    return MagicMock()


@pytest.fixture
def queue(mock_redis: MagicMock) -> ProposalQueue:
    with patch("sophia.feedback.proposal_queue.redis") as mock_redis_mod:
        mock_redis_mod.from_url.return_value = mock_redis
        return ProposalQueue(RedisConfig())


def test_enqueue_then_claim_and_ack_exact_raw(queue, mock_redis):
    proposal = {"proposal_id": "p-1", "proposed_nodes": [{"name": "Alice"}]}
    message_id = queue.enqueue(proposal, conversation_id="conv-1")
    key, pushed_json = mock_redis.lpush.call_args.args
    assert key == queue.QUEUE_KEY
    message = json.loads(pushed_json)
    assert message_id.startswith("pq-")
    assert message["id"] == message_id
    assert message["payload"] == proposal
    assert message["conversation_id"] == "conv-1"
    assert message["attempts"] == 0
    assert "created_at" in message

    raw = pushed_json.encode()
    mock_redis.lindex.return_value = None
    mock_redis.blmove.return_value = raw
    claim = queue.claim(timeout=2)
    assert claim == Claim(raw, message)
    mock_redis.lindex.assert_called_once_with(queue.PROCESSING_KEY, -1)
    mock_redis.blmove.assert_called_once_with(
        queue.QUEUE_KEY, queue.PROCESSING_KEY, 2, src="RIGHT", dest="LEFT"
    )
    mock_redis.lrem.assert_not_called()
    mock_redis.lrem.return_value = 1
    assert queue.ack(claim)
    mock_redis.lrem.assert_called_once_with(queue.PROCESSING_KEY, -1, raw)


def test_claim_retries_existing_processing_before_pending(queue, mock_redis):
    raw = '{ "id": "retry", "payload": {} }'
    mock_redis.lindex.return_value = raw
    assert queue.claim() == Claim(raw, {"id": "retry", "payload": {}})
    mock_redis.blmove.assert_not_called()


def test_claim_timeout_returns_none(queue, mock_redis):
    mock_redis.lindex.return_value = None
    mock_redis.blmove.return_value = None
    assert queue.claim(timeout=1) is None


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"invalid json",
        b"\xff",
        b"[]",
        "null",
        b'{"id":"a","id":"b"}',
        b'{"payload":{"confidence":NaN}}',
    ],
)
def test_malformed_claim_retains_raw(queue, mock_redis, raw):
    mock_redis.lindex.return_value = raw
    claim = queue.claim()
    assert claim.raw == raw and claim.message is None and claim.error
    mock_redis.blmove.assert_not_called()
    mock_redis.lrem.assert_not_called()


def test_reject_preserves_non_unicode_data_and_reason(queue, mock_redis):
    claim = Claim(b"\xff\x00", None, "bad")
    mock_redis.eval.return_value = 1
    assert queue.reject(claim, "malformed JSON")
    script, count, processing, dead_letters, raw, record = (
        mock_redis.eval.call_args.args
    )
    assert count == 2 and processing == queue.PROCESSING_KEY
    assert dead_letters == queue.DEAD_LETTER_KEY and raw == claim.raw
    assert "LREM" in script and "RPUSH" in script
    decoded = json.loads(record)
    assert decoded["raw_encoding"] == "base64"
    assert base64.b64decode(decoded["raw"]) == claim.raw
    assert decoded["reason"] == "malformed JSON"
    mock_redis.lrem.assert_not_called()


def test_recover_abandoned_uses_one_atomic_operation(queue, mock_redis):
    mock_redis.eval.return_value = 2
    assert queue.recover_abandoned() == 2
    script, count, processing, pending = mock_redis.eval.call_args.args
    assert (
        count == 2 and processing == queue.PROCESSING_KEY and pending == queue.QUEUE_KEY
    )
    assert "LMOVE" in script and "'LEFT', 'RIGHT'" in script


def test_store_and_read_context(queue, mock_redis):
    graph_item = {"node_uuid": "n-1", "name": "Alice", "score": 0.1}
    association_item = {"kind": "association", "name": "Madrid"}
    context = [graph_item, association_item]
    generation = "00000000000000001234:" + "0" * 64 + ":01"
    mock_redis.eval.return_value = 1
    assert queue.store_context("conv-42", context, ttl=1800, generation=generation)
    (
        script,
        count,
        key,
        generation_key,
        stages_key,
        actual_generation,
        payload,
        ttl,
        graph,
        associations,
    ) = mock_redis.eval.call_args.args
    assert count == 3 and "MSET" in script
    assert key == queue.CONTEXT_PREFIX + "conv-42"
    assert generation_key == queue.GENERATION_PREFIX + "conv-42"
    assert stages_key == queue.STAGES_PREFIX + "conv-42"
    assert actual_generation == generation and json.loads(payload) == context
    assert json.loads(f"[{graph}]") == [graph_item]
    assert json.loads(f"[{associations}]") == [association_item]
    assert ttl == 1800
    mock_redis.get.return_value = payload.encode()
    assert queue.get_context("conv-42") == context
    mock_redis.get.assert_called_once_with(key)


def test_store_legacy_context_reports_rejection(queue, mock_redis):
    mock_redis.eval.return_value = 0
    assert not queue.store_context("conversation", [])
    assert mock_redis.eval.call_args.args[5] == ""


@pytest.mark.parametrize("generation", ["1:2:3", "", "one", "0" * 88])
def test_invalid_generation_is_rejected_before_mutation(queue, mock_redis, generation):
    with pytest.raises(ValueError, match="generation"):
        queue.store_context("conversation", [], generation=generation)
    mock_redis.eval.assert_not_called()


def test_missing_context_and_pending_count(queue, mock_redis):
    mock_redis.get.return_value = None
    mock_redis.llen.return_value = 7
    assert queue.get_context("unknown") == []
    assert queue.pending_count() == 7
    mock_redis.llen.assert_called_once_with(queue.QUEUE_KEY)


def test_enqueue_without_conversation_id(queue, mock_redis):
    assert queue.enqueue({"proposal_id": "p-2"}).startswith("pq-")
    assert json.loads(mock_redis.lpush.call_args.args[1])["conversation_id"] is None
