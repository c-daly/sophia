"""Redis-backed FIFO proposal claims and generation-aware context publication."""

import base64
from dataclasses import dataclass
import json
import re
import uuid
import zlib
from datetime import datetime, timezone
from typing import Any

import redis

from logos_config import RedisConfig

# Publish the latest graph context and the associations from either stage of
# the same request. The stage fragments retain each original payload for exact
# retries and are replaced when a new request arrives. Only strings pass
# through cjson; the original serialized context items keep their exact JSON.
_STORE_CONTEXT = """
local current = redis.call('GET', KEYS[2])
local generation = ARGV[1]
local stage = string.sub(generation, -2)
local turn = string.sub(generation, 1, -3)
local current_stage = current and string.sub(current, -2)
local staged = stage == '00' or stage == '01'
local same_turn = staged and current and string.sub(current, 1, -3) == turn
                  and (current_stage == '00' or current_stage == '01')

if current and (generation == '' or (generation < current and not same_turn)) then
    return 0
end

if not staged then
    if current and generation == current then
        return redis.call('GET', KEYS[1]) == ARGV[2] and 1 or 0
    end
    if generation == '' then
        redis.call('SETEX', KEYS[1], ARGV[3], ARGV[2])
    else
        redis.call('MSET', KEYS[1], ARGV[2], KEYS[2], generation)
        redis.call('EXPIRE', KEYS[1], ARGV[3])
        redis.call('EXPIRE', KEYS[2], ARGV[3])
    end
    redis.call('DEL', KEYS[3])
    return 1
end

local fragments = {turn=turn}
if same_turn then
    local retained = redis.call('GET', KEYS[3])
    if retained then
        local ok, decoded = pcall(cjson.decode, retained)
        if not ok or type(decoded) ~= 'table' or decoded.turn ~= turn
                or not decoded[current_stage] then
            return 0
        end
        fragments = decoded
    else
        -- Earlier releases published graph-only context without stage metadata.
        local context = redis.call('GET', KEYS[1])
        if not context then return 0 end
        fragments[current_stage] = {payload=context, graph=string.sub(context, 2, -2), associations=''}
    end
end

local existing = fragments[stage]
if existing then
    return existing.payload == ARGV[2] and 1 or 0
end
fragments[stage] = {payload=ARGV[2], graph=ARGV[4], associations=ARGV[5]}
local latest = fragments['01'] and '01' or '00'
local user_associations = fragments['00'] and fragments['00'].associations or ''
local assistant_associations = fragments['01'] and fragments['01'].associations or ''

local parts = {}
if fragments[latest].graph ~= '' then
    table.insert(parts, fragments[latest].graph)
end
if user_associations ~= '' then table.insert(parts, user_associations) end
if assistant_associations ~= '' and assistant_associations ~= user_associations then
    table.insert(parts, assistant_associations)
end
local payload = '[' .. table.concat(parts, ',') .. ']'
local ttl = tonumber(ARGV[3]) * 1000
if same_turn and stage < current_stage then
    -- A late earlier stage can contribute fresh evidence without extending
    -- the lifetime of the already published latest generation.
    local remaining = redis.call('PTTL', KEYS[2])
    if remaining >= 0 then ttl = math.max(1, remaining) end
end
redis.call('MSET', KEYS[1], payload, KEYS[2], turn .. latest, KEYS[3], cjson.encode(fragments))
for _, key in ipairs(KEYS) do redis.call('PEXPIRE', key, ttl) end
return 1
"""

# Intake and graph processing can finish turns in different orders. Keep the
# most recent direct recall independently, including an explicit miss. A retry
# must neither replace a different result nor renew the original expiry.
_STORE_RECOLLECTION = """
local previous = redis.call('GET', KEYS[1])
if previous then
    if previous == ARGV[2] then return 1 end
    local ok, record = pcall(cjson.decode, previous)
    if ok and type(record) == 'table' and type(record.generation) == 'string'
            and record.generation >= ARGV[1] then return 0 end
end
redis.call('SETEX', KEYS[1], ARGV[3], ARGV[2])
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


# A lost reply can leave the owner unsure whether the move committed.
# Check the oldest exact bytes in the same command, before touching either list.
_HANDOFF = """
if redis.call('LINDEX', KEYS[1], -1) ~= ARGV[1] then return 0 end
redis.call('LMOVE', KEYS[1], KEYS[2], 'RIGHT', 'LEFT')
return 1
"""


class ProposalQueue:
    """Durable pending/processing lists consumed by the owned Sophia writer."""

    QUEUE_KEY = "sophia:proposals:pending"
    PROCESSING_KEY = "sophia:proposals:processing"
    DEAD_LETTER_KEY = "sophia:proposals:dead-letter"
    CONTEXT_PREFIX = "sophia:context:"
    GENERATION_PREFIX = "sophia:context-generation:"
    STAGES_PREFIX = "sophia:context-stages:"
    RECOLLECTION_PREFIX = "sophia:recollection:"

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

    def peek(self, count: int) -> list[Claim]:
        """Read the oldest pending envelopes without claiming or acknowledging any."""
        if count <= 0:
            return []
        values = self.redis.lrange(self.QUEUE_KEY, -count, -1)
        return [_parse_claim(raw) for raw in reversed(values)]

    def recover_abandoned(self) -> int:
        """Recover earlier processing claims ahead of pending work after ownership."""
        return int(self.redis.eval(_RECOVER, 2, self.PROCESSING_KEY, self.QUEUE_KEY))

    def handoff(self, claim: Claim) -> bool:
        """Transfer the admitted proposal, keeping the full original vector payload."""
        return self._transfer(claim, GraphProposalQueue.QUEUE_KEY)

    def handoff_speech(self, claim: Claim, conversation_id: str) -> bool:
        """Keep the original claim durable until ordered speech work finishes."""
        return self._transfer(claim, SpeechQueue.pending_key(conversation_id))

    def _transfer(self, claim: Claim, destination: str) -> bool:
        return bool(
            self.redis.eval(
                _HANDOFF,
                2,
                self.PROCESSING_KEY,
                destination,
                claim.raw,
            )
        )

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
        """Publish the applicable graph context and same-request associations."""
        if type(ttl) is not int or not 1 <= ttl <= 2**31 - 1:
            raise ValueError("context TTL must be a positive integer")
        if generation is not None and (
            not isinstance(generation, str) or not _GENERATION.fullmatch(generation)
        ):
            raise ValueError("invalid context generation")
        key = f"{self.CONTEXT_PREFIX}{conversation_id}"
        generation_key = f"{self.GENERATION_PREFIX}{conversation_id}"
        stages_key = f"{self.STAGES_PREFIX}{conversation_id}"
        payload = json.dumps(
            context, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        graph = json.dumps(
            [item for item in context if item.get("kind") != "association"],
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )[1:-1]
        associations = json.dumps(
            [item for item in context if item.get("kind") == "association"],
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )[1:-1]
        return bool(
            self.redis.eval(
                _STORE_CONTEXT,
                3,
                key,
                generation_key,
                stages_key,
                generation or "",
                payload,
                ttl,
                graph,
                associations,
            )
            == 1
        )

    def store_recollection(
        self, life_id: str, conversation_id: str, recollection: dict[str, Any], ttl: int
    ) -> bool:
        """Publish one expiring AM result without advancing or clearing graph context."""
        generation = recollection.get("generation")
        if (
            not isinstance(generation, str)
            or not _GENERATION.fullmatch(generation)
            or not generation.endswith(":00")
        ):
            raise ValueError("invalid recollection generation")
        if type(ttl) is not int or not 1 <= ttl <= 2**31 - 1:
            raise ValueError("context TTL must be a positive integer")
        scope = json.dumps([life_id, conversation_id], separators=(",", ":"))
        payload = json.dumps(
            recollection, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return bool(
            self.redis.eval(
                _STORE_RECOLLECTION,
                1,
                self.RECOLLECTION_PREFIX + scope,
                generation,
                payload,
                ttl,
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


class GraphProposalQueue(ProposalQueue):
    """A separate FIFO for admitted proposals, sharing the owner's Redis pool."""

    QUEUE_KEY = "sophia:proposals:graph:pending"
    PROCESSING_KEY = "sophia:proposals:graph:processing"

    def __init__(self, intake: ProposalQueue) -> None:
        self.redis = intake.redis


class SpeechQueue(ProposalQueue):
    """Stable FIFO assignment across restarts. Each partition has one consumer."""

    # This is a persistent routing contract. Drain both lists before changing it.
    PARTITIONS = 2
    PREFIX = "sophia:proposals:speech:v1:"

    @classmethod
    def pending_key(cls, conversation_id: str) -> str:
        lane = zlib.crc32(conversation_id.encode()) % cls.PARTITIONS
        return f"{cls.PREFIX}{lane}:pending"

    def __init__(self, intake: ProposalQueue, lane: int) -> None:
        if not 0 <= lane < self.PARTITIONS:
            raise ValueError("invalid speech queue")
        self.redis = intake.redis
        self.QUEUE_KEY = f"{self.PREFIX}{lane}:pending"
        self.PROCESSING_KEY = f"{self.PREFIX}{lane}:processing"
