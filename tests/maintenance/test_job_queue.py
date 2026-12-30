"""Tests for MaintenanceQueue Redis-backed job queue."""

import json
from unittest.mock import MagicMock


from sophia.maintenance.job_queue import (
    MaintenanceJob,
    MaintenanceQueue,
    PRIORITY_KEYS,
    PRIORITY_ORDER,
)


class TestMaintenanceQueue:
    """Tests for MaintenanceQueue."""

    def setup_method(self) -> None:
        """Set up test fixtures."""
        self.mock_redis = MagicMock()
        self.queue = MaintenanceQueue(self.mock_redis)

    def test_enqueue_creates_job_with_metadata(self) -> None:
        """Enqueue should create a job with UUID, type, priority, and timestamp."""
        job_id = self.queue.enqueue(
            "consolidation", priority="high", params={"threshold": 0.8}
        )

        assert isinstance(job_id, str)
        assert job_id.startswith("maint-")

        # Verify lpush was called with correct queue key
        self.mock_redis.lpush.assert_called_once()
        call_args = self.mock_redis.lpush.call_args
        assert call_args[0][0] == PRIORITY_KEYS["high"]

        # Parse the pushed JSON and verify structure
        pushed_data = json.loads(call_args[0][1])
        assert pushed_data["id"] == job_id
        assert pushed_data["job_type"] == "consolidation"
        assert pushed_data["priority"] == "high"
        assert pushed_data["params"] == {"threshold": 0.8}
        assert pushed_data["attempts"] == 0
        assert "created_at" in pushed_data

    def test_enqueue_defaults(self) -> None:
        """Enqueue with defaults should use normal priority and empty params."""
        self.queue.enqueue("pruning")

        call_args = self.mock_redis.lpush.call_args
        assert call_args[0][0] == PRIORITY_KEYS["normal"]
        pushed_data = json.loads(call_args[0][1])
        assert pushed_data["priority"] == "normal"
        assert pushed_data["params"] == {}

    def test_enqueue_low_priority_uses_low_key(self) -> None:
        """Enqueue with low priority should push to the low-priority key."""
        self.queue.enqueue("pruning", priority="low")

        call_args = self.mock_redis.lpush.call_args
        assert call_args[0][0] == PRIORITY_KEYS["low"]

    def test_dequeue_returns_job(self) -> None:
        """Dequeue should return a MaintenanceJob when data is available."""
        job_data = {
            "id": "maint-abc123",
            "job_type": "consolidation",
            "priority": "normal",
            "params": {},
            "created_at": "2026-01-01T00:00:00",
            "attempts": 0,
        }
        self.mock_redis.brpop.return_value = (
            PRIORITY_KEYS["normal"],
            json.dumps(job_data),
        )

        job = self.queue.dequeue(timeout=1)

        assert job is not None
        assert isinstance(job, MaintenanceJob)
        assert job.id == "maint-abc123"
        assert job.job_type == "consolidation"
        assert job.priority == "normal"
        assert job.attempts == 0
        self.mock_redis.brpop.assert_called_once_with(PRIORITY_ORDER, timeout=1)

    def test_dequeue_returns_none_on_timeout(self) -> None:
        """Dequeue should return None when brpop times out."""
        self.mock_redis.brpop.return_value = None

        job = self.queue.dequeue(timeout=1)

        assert job is None

    def test_dequeue_zero_timeout_is_nonblocking(self) -> None:
        """Redis BRPOP zero blocks; use the atomic ordered RPOP instead."""
        self.mock_redis.eval.return_value = None

        assert self.queue.dequeue(timeout=0) is None
        self.mock_redis.brpop.assert_not_called()
        args = self.mock_redis.eval.call_args.args
        assert "RPOP" in args[0]
        assert args[1:] == (len(PRIORITY_ORDER), *PRIORITY_ORDER)

    def test_dequeue_zero_timeout_decodes_same_job(self) -> None:
        data = {
            "id": "maint-nowait",
            "job_type": "consolidation",
            "priority": "high",
            "params": {"key": "value"},
            "created_at": "2026-01-01T00:00:00+00:00",
            "attempts": 1,
        }
        self.mock_redis.eval.return_value = json.dumps(data).encode()

        assert self.queue.dequeue(timeout=0) == MaintenanceJob(**data)
        self.mock_redis.brpop.assert_not_called()

    def test_pending_count(self) -> None:
        """pending_count should return the sum of all priority queue lengths."""
        self.mock_redis.llen.side_effect = [2, 3, 1, 0, 1, 0]

        assert self.queue.pending_count() == 7
        assert self.mock_redis.llen.call_count == len(PRIORITY_ORDER)

    def test_cold_graph_keeps_deferred_work_out_of_both_pop_paths(self) -> None:
        ready = MagicMock(return_value=False)
        queue = MaintenanceQueue(self.mock_redis, graph_ready=ready)
        job = MaintenanceJob("same", "type_rollup", "high", {"n": 1}, "then", 2)
        queue.defer(job)
        deferred_key, raw = self.mock_redis.lpush.call_args.args
        assert MaintenanceJob(**json.loads(raw)) == job
        assert job.attempts == 2
        self.mock_redis.brpop.return_value = None
        self.mock_redis.eval.return_value = None
        assert queue.dequeue(timeout=1) is None
        assert queue.dequeue(timeout=0) is None
        active = list(PRIORITY_KEYS.values())
        assert deferred_key not in active
        self.mock_redis.brpop.assert_called_once_with(active, timeout=1)
        assert self.mock_redis.eval.call_args.args[2:] == tuple(active)

        ready.return_value = True
        self.mock_redis.brpop.return_value = deferred_key, raw
        assert queue.dequeue() == job
        assert self.mock_redis.brpop.call_args.args[0][0] == deferred_key

    def test_requeue_increments_attempts(self) -> None:
        """Requeue should increment attempts and push back to correct priority key."""
        job = MaintenanceJob(
            id="maint-abc123",
            job_type="consolidation",
            priority="normal",
            params={},
            created_at="2026-01-01T00:00:00",
            attempts=1,
        )

        self.queue.requeue(job)

        assert job.attempts == 2
        self.mock_redis.lpush.assert_called_once()
        call_args = self.mock_redis.lpush.call_args
        assert call_args[0][0] == PRIORITY_KEYS["normal"]

    def test_requeue_high_priority_uses_high_key(self) -> None:
        """Requeue should push to the high-priority key for high-priority jobs."""
        job = MaintenanceJob(
            id="maint-abc123",
            job_type="consolidation",
            priority="high",
            params={},
            created_at="2026-01-01T00:00:00",
            attempts=0,
        )

        self.queue.requeue(job)

        call_args = self.mock_redis.lpush.call_args
        assert call_args[0][0] == PRIORITY_KEYS["high"]

    def test_requeue_moves_to_failed_after_max_retries(self) -> None:
        """Requeue should move job to failed queue when max retries exceeded."""
        job = MaintenanceJob(
            id="maint-abc123",
            job_type="consolidation",
            priority="normal",
            params={},
            created_at="2026-01-01T00:00:00",
            attempts=3,  # Already at MAX_RETRIES
        )

        self.queue.requeue(job)

        # Should push to failed key, not pending
        call_args = self.mock_redis.lpush.call_args
        assert call_args[0][0] == "sophia:maintenance:failed"
        pushed_data = json.loads(call_args[0][1])
        assert "failed_at" in pushed_data
