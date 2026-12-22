"""Redis-backed FIFO proposal claims and generation-aware context publication."""

import base64
from dataclasses import dataclass
import json
import re
import uuid
from datetime import datetime, timezone
from typing import Any

import redis

from logos_config import RedisConfig

# Context and generation are published together, with the same cache lifetime.
# A retry may acknowledge an identical publication without extending its TTL.
_STORE_CONTEXT = """
local current = redis.call('GET', KEYS[2])
local generation = ARGV[1]
if current then
    if generation == '' or generation < current then return 0 end
    if generation == current then
        if redis.call('GET', KEYS[1]) == ARGV[2] then return 1 end
        return 0
    end
end
if generation == '' then
    redis.call('SETEX', KEYS[1], ARGV[3], ARGV[2])
else
    redis.call('MSET', KEYS[1], ARGV[2], KEYS[2], generation)
    redis.call('EXPIRE', KEYS[1], ARGV[3])
    redis.call('EXPIRE', KEYS[2], ARGV[3])
end
return 1
"""

# Processing is newest-left just like pending. Move newest processing items
# first onto the right of pending so the oldest recovered item is consumed first.
_RECOVER = """
local moved = 0
while redis.call('LMOVE', KEYS[1], KEYS[2], 'LEFT', 'RIGHT') do
    moved = moved + 1
end
return moved
"""

# Check the exact claim still exists, write the auditable dead letter, then
# remove one matching oldest claim. If the dead-letter write fails the original
# claim remains. The atomic script excludes races between those operations.
_REJECT = """
if not redis.call('LPOS', KEYS[1], ARGV[1]) then return 0 end
redis.call('RPUSH', KEYS[2], ARGV[2])
return redis.call('LREM', KEYS[1], -1, ARGV[1])
"""

_GENERATION = re.compile(r"[0-9]{20}:[0-9a-f]{64}:[0-9]{2}")


@dataclass(frozen=True)
class Claim:
    """A Redis delivery with its exact original transport bytes."""

    raw: bytes | str
    message: dict[str, Any] | None
    error: str | None = None


def _unique_object(fields: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(fields)
    if len(result) != len(fields):
        raise ValueError("duplicate JSON object field")
    return result


def _invalid_constant(value: str) -> None:
    raise ValueError(f"non-JSON numeric constant: {value}")


def _parse_claim(raw: bytes | str) -> Claim:
    try:
        message = json.loads(
            raw, object_pairs_hook=_unique_object, parse_constant=_invalid_constant
        )
    except (ValueError, RecursionError):
        return Claim(raw, None, "malformed JSON proposal message")
    if not isinstance(message, dict):
        return Claim(raw, None, "proposal message is not a JSON object")
    return Claim(raw, message)


class ProposalQueue:
    """Durable pending/processing lists consumed by the owned Sophia writer."""

    QUEUE_KEY = "sophia:proposals:pending"
    PROCESSING_KEY = "sophia:proposals:processing"
    DEAD_LETTER_KEY = "sophia:proposals:dead-letter"
    CONTEXT_PREFIX = "sophia:context:"
    GENERATION_PREFIX = "sophia:context-generation:"

    def __init__(self, redis_config: RedisConfig) -> None:
        self.redis = redis.from_url(redis_config.url)

    def enqueue(self, proposal: dict, conversation_id: str | None = None) -> str:
        message_id = f"pq-{uuid.uuid4()}"
        message = {
            "id": message_id,
            "payload": proposal,
            "conversation_id": conversation_id,
            "attempts": 0,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        self.redis.lpush(self.QUEUE_KEY, json.dumps(message))
        return message_id

    def claim(self, timeout: int = 1) -> Claim | None:
        """Retry the oldest unacknowledged claim, or atomically move pending work."""
        raw = self.redis.lindex(self.PROCESSING_KEY, -1)
        if raw is None:
            raw = self.redis.blmove(
                self.QUEUE_KEY, self.PROCESSING_KEY, timeout, src="RIGHT", dest="LEFT"
            )
        return _parse_claim(raw) if raw is not None else None

    def recover_abandoned(self) -> int:
        """Recover earlier processing claims ahead of pending work after ownership."""
        return int(self.redis.eval(_RECOVER, 2, self.PROCESSING_KEY, self.QUEUE_KEY))

    def ack(self, claim: Claim) -> bool:
        """Remove exactly one matching oldest processing claim after durable completion."""
        return bool(self.redis.lrem(self.PROCESSING_KEY, -1, claim.raw) == 1)

    def reject(self, claim: Claim, reason: str) -> bool:
        """Atomically dead-letter unprocessable data and remove its exact claim."""
        if not isinstance(reason, str) or not reason:
            raise ValueError("a dead letter requires a reason")
        raw = claim.raw.encode("utf-8") if isinstance(claim.raw, str) else claim.raw
        record = json.dumps(
            {
                "raw": base64.b64encode(raw).decode("ascii"),
                "raw_encoding": "base64",
                "reason": reason,
            }
        )
        return bool(
            self.redis.eval(
                _REJECT, 2, self.PROCESSING_KEY, self.DEAD_LETTER_KEY, claim.raw, record
            )
            == 1
        )

    def store_context(
        self,
        conversation_id: str,
        context: list[dict],
        ttl: int = 3600,
        *,
        generation: str | None = None,
    ) -> bool:
        """Publish a complete context only at an applicable generation."""
        if type(ttl) is not int or not 1 <= ttl <= 2**31 - 1:
            raise ValueError("context TTL must be a positive integer")
        if generation is not None and (
            not isinstance(generation, str) or not _GENERATION.fullmatch(generation)
        ):
            raise ValueError("invalid context generation")
        key = f"{self.CONTEXT_PREFIX}{conversation_id}"
        generation_key = f"{self.GENERATION_PREFIX}{conversation_id}"
        payload = json.dumps(
            context, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return bool(
            self.redis.eval(
                _STORE_CONTEXT, 2, key, generation_key, generation or "", payload, ttl
            )
            == 1
        )

    def get_context(self, conversation_id: str) -> list[dict]:
        key = f"{self.CONTEXT_PREFIX}{conversation_id}"
        data = self.redis.get(key)
        if data:
            parsed: list[dict] = json.loads(data)
            return parsed
        return []

    def pending_count(self) -> int:
        count: int = self.redis.llen(self.QUEUE_KEY)
        return count
