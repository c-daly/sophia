"""Short-lived Redis copies of foreground utterances verified by this owner."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from typing import cast

from logos_events.language import ConversationUtterance
from redis import Redis
from redis.exceptions import RedisError

from sophia.cognition.experience_store import JournalReadRecord

_TTL_SECONDS = 300


class TranscriptCache:
    """Redis never supplies the candidate list, page cursor or completion bound."""

    def __init__(self, client: Redis) -> None:
        self._client = client
        # Reopening a life requires fresh verification, even with a warm broker.
        self._secret = secrets.token_bytes(32)

    @staticmethod
    def _key(life_id: str, chat: str, record: JournalReadRecord) -> str | None:
        if record.receipt is None or record.event_id.startswith("followup-output:"):
            return None
        # Bind the verified index and receipt to the requested scope. A moved
        # entry, changed index or different receipt must miss.
        scope = json.dumps(
            [life_id, chat, record.sequence, record.event_id, dict(record.properties)],
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        return (
            "logos:sophia:transcript:v1:"
            + hashlib.sha256(scope + record.receipt).hexdigest()
        )

    def _tag(self, key: str, raw: bytes) -> bytes:
        return hmac.digest(self._secret, key.encode() + raw, "sha256")

    def lookup(
        self, life_id: str, chat: str, records: tuple[JournalReadRecord, ...]
    ) -> dict[int, ConversationUtterance]:
        keys = {
            key: record.sequence
            for record in records
            if (key := self._key(life_id, chat, record)) is not None
        }
        if not keys:
            return {}
        try:
            values = cast(list[bytes | None], self._client.mget(list(keys)))
        except (RedisError, OSError):
            return {}
        found = {}
        for key, value in zip(keys, values):
            if not isinstance(value, bytes) or len(value) <= 32:
                continue
            tag, raw = value[:32], value[32:]
            if hmac.compare_digest(tag, self._tag(key, raw)):
                found[keys[key]] = ConversationUtterance.model_validate_json(raw)
        return found

    def remember(
        self, verified: list[tuple[JournalReadRecord, ConversationUtterance]]
    ) -> None:
        if not verified:
            return
        try:
            with self._client.pipeline(transaction=False) as pipe:
                for record, message in verified:
                    if message.kind != "foreground":
                        # Re-verify the linked action on every follow-up read.
                        continue
                    key = self._key(message.life_id, message.conversation_id, record)
                    if key is not None:
                        raw = message.model_dump_json().encode()
                        pipe.set(key, self._tag(key, raw) + raw, ex=_TTL_SECONDS)
                pipe.execute()
        except (RedisError, OSError):
            # A cache outage cannot turn a successful durable read into a failure.
            return
