"""Feedback delivery survives transient Redis failures."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError

from sophia.api.app import _stop_feedback_delivery
from sophia.feedback.queue import FeedbackQueue
from sophia.feedback.worker import FeedbackWorker

pytestmark = pytest.mark.unit


@pytest.mark.asyncio
async def test_feedback_worker_resumes_after_redis_disconnect_and_timeout():
    queue = MagicMock(spec=FeedbackQueue)
    message = {"id": "feedback-1", "payload": {"feedback_type": "plan"}, "attempts": 0}
    queue.dequeue.side_effect = [
        RedisConnectionError("connection closed"),
        RedisTimeoutError("read timed out"),
        message,
    ]
    worker = FeedbackWorker(queue, "http://hermes")

    async def deliver(*args, **kwargs):
        worker.stop()
        return httpx.Response(201)

    with (
        patch("sophia.feedback.worker.httpx.AsyncClient") as factory,
        patch("sophia.feedback.worker.logger.warning") as warning,
    ):
        client = factory.return_value.__aenter__.return_value
        client.post = AsyncMock(side_effect=deliver)
        await asyncio.wait_for(worker.start(), timeout=5)

    assert queue.dequeue.call_count == 3
    client.post.assert_awaited_once_with(
        "http://hermes/feedback", json=message["payload"]
    )
    queue.requeue.assert_not_called()
    queue.requeue_with_backoff.assert_not_called()
    queue.move_to_failed.assert_not_called()
    assert warning.call_count == 2
    warning.assert_called_with(
        "Feedback queue unavailable during dequeue; retrying in one second",
        exc_info=True,
    )


@pytest.mark.asyncio
async def test_post_dequeue_write_failure_is_not_treated_as_an_empty_queue():
    queue = MagicMock(spec=FeedbackQueue)
    queue.dequeue.return_value = {
        "id": "feedback-1",
        "payload": {"feedback_type": "plan"},
        "attempts": 0,
    }
    queue.requeue_with_backoff.side_effect = RedisConnectionError("write failed")
    worker = FeedbackWorker(queue, "http://hermes")

    with patch("sophia.feedback.worker.httpx.AsyncClient") as factory:
        client = factory.return_value.__aenter__.return_value
        client.post = AsyncMock(return_value=httpx.Response(503))
        with pytest.raises(RedisConnectionError, match="write failed"):
            await asyncio.wait_for(worker.start(), timeout=2)

    queue.dequeue.assert_called_once_with(timeout=1)
    queue.requeue_with_backoff.assert_called_once_with(queue.dequeue.return_value)


@pytest.mark.asyncio
async def test_feedback_shutdown_observes_previously_failed_worker():
    worker = MagicMock(spec=FeedbackWorker)

    async def failed_worker():
        raise RuntimeError("unexpected worker failure")

    task = asyncio.create_task(failed_worker())
    await asyncio.sleep(0)
    assert task.done()

    with patch("sophia.api.app.logger.exception") as logged:
        await _stop_feedback_delivery(worker, task)

    worker.stop.assert_called_once_with()
    logged.assert_called_once_with("Feedback worker stopped with an error")


@pytest.mark.asyncio
async def test_feedback_shutdown_cancels_pending_retry():
    queue = MagicMock(spec=FeedbackQueue)
    queue.dequeue.side_effect = RedisConnectionError("unavailable")
    worker = FeedbackWorker(queue, "http://hermes")
    retry_started = asyncio.Event()

    async def retry_sleep(delay):
        assert delay == 1
        retry_started.set()
        await asyncio.Future()

    with patch("sophia.feedback.worker.asyncio.sleep", side_effect=retry_sleep):
        task = asyncio.create_task(worker.start())
        await asyncio.wait_for(retry_started.wait(), timeout=2)
        await asyncio.wait_for(_stop_feedback_delivery(worker, task), timeout=0.5)

    assert task.cancelled()
