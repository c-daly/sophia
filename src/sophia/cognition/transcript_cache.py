"""Short-lived Redis copies of foreground utterances verified by this owner."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from typing import cast

from logos_events.language import ConversationUtterance
from pydantic import BaseModel, ConfigDict
from redis import Redis
from redis.exceptions import RedisError

from sophia.cognition.experience import CODEC_VERSION, AdmissionReceipt
from sophia.cognition.experience_store import JournalReadRecord

_TTL_SECONDS = 300
MAX_QUOTE_CHARS = 1024


class RecollectionQuote(BaseModel):
    """The bounded speech excerpt. Selection and chronology stay in memory."""

    model_config = ConfigDict(frozen=True)
    request_id: str
    role: str
    text: str
    truncated: bool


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

    def _load(self, keys: dict[str, int]) -> dict[int, bytes]:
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
                found[keys[key]] = raw
        return found

    def _save(self, verified: dict[str, bytes]) -> None:
        if not verified:
            return
        try:
            with self._client.pipeline(transaction=False) as pipe:
                for key, raw in verified.items():
                    pipe.set(key, self._tag(key, raw) + raw, ex=_TTL_SECONDS)
                pipe.execute()
        except (RedisError, OSError):
            # A cache outage cannot turn a successful durable read into a failure.
            return

    def lookup(
        self, life_id: str, chat: str, records: tuple[JournalReadRecord, ...]
    ) -> dict[int, ConversationUtterance]:
        keys = {
            key: record.sequence
            for record in records
            if (key := self._key(life_id, chat, record)) is not None
        }
        return {
            seq: ConversationUtterance.model_validate_json(raw)
            for seq, raw in self._load(keys).items()
        }

    def remember(
        self, verified: list[tuple[JournalReadRecord, ConversationUtterance]]
    ) -> None:
        # Re-verify the linked action on every follow-up read.
        self._save(
            {
                key: message.model_dump_json().encode()
                for record, message in verified
                if message.kind == "foreground"
                and (key := self._key(message.life_id, message.conversation_id, record))
                is not None
            }
        )

    @staticmethod
    def _quote_key(chat: str, receipt: AdmissionReceipt) -> str | None:
        # No journal index is available for a spontaneous association. Never
        # let these excerpts substitute for index-verified transcript entries.
        if (
            receipt.codec_version != CODEC_VERSION
            or receipt.source_digest is None
            or receipt.event_id.startswith("followup-output:")
            or not receipt.in_conversation(chat)
        ):
            return None
        return "logos:sophia:quote:v1:" + hashlib.sha256(receipt.to_bytes()).hexdigest()

    def lookup_quotes(
        self, chat: str, receipts: tuple[AdmissionReceipt, ...]
    ) -> dict[int, RecollectionQuote]:
        keys = {
            key: receipt.sequence
            for receipt in receipts
            if (key := self._quote_key(chat, receipt)) is not None
        }
        return {
            seq: RecollectionQuote.model_validate_json(raw)
            for seq, raw in self._load(keys).items()
        }

    def remember_quotes(
        self, chat: str, verified: list[tuple[AdmissionReceipt, RecollectionQuote]]
    ) -> None:
        self._save(
            {
                key: quote.model_dump_json().encode()
                for receipt, quote in verified
                if (key := self._quote_key(chat, receipt)) is not None
            }
        )
