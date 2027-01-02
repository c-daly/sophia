"""Replay completed utterances from the continuing life without changing it."""

from __future__ import annotations

import re
from time import monotonic
from typing import Literal, Protocol

from logos_events.language import ConversationMessagePage, ConversationUtterance

from sophia.cognition.experience import AdmissionReceipt, Experience, ExperienceKind
from sophia.cognition.experience_service import ExperienceCoordinator
from sophia.cognition.experience_store import (
    AdmissionInProgress,
    CorruptExperienceStore,
    JournalReadPage,
    JournalReadRecord,
)
from sophia.cognition.followup_communication import FollowupCommunicationSelector
from sophia.cognition.followup_realization import verify_followup_output
from sophia.cognition.transcript_cache import TranscriptCache


class ConversationJournal(Protocol):
    def inspect_entry(
        self, life_id: str, event_id: str
    ) -> JournalReadRecord | None: ...

    def inspect_conversation_messages(
        self,
        life_id: str,
        conversation_id: str,
        *,
        after_sequence: int = 0,
        limit: int = 50,
    ) -> JournalReadPage | None: ...


class ConversationTranscript:
    """Read verified messages of one active life with a completion cursor."""

    def __init__(
        self,
        experiences: ExperienceCoordinator,
        journal: ConversationJournal,
        cache: TranscriptCache | None = None,
    ) -> None:
        self._experiences = experiences
        self._journal = journal
        self._cache = cache

    @property
    def life_id(self) -> str:
        return self._experiences.life_id

    def check_readable(self, conversation_id: str | None = None) -> int:
        return self._experiences.check_readable(transcript=conversation_id)

    def _read_occurrence(self, event_id: str) -> tuple[Experience, AdmissionReceipt]:
        entry = self._journal.inspect_entry(self.life_id, event_id)
        if entry is None:
            raise CorruptExperienceStore("transcript occurrence absent from journal")
        try:
            return self._experiences.read_committed_occurrence(entry)
        except ValueError as error:
            raise CorruptExperienceStore(
                "transcript occurrence failed readback"
            ) from error

    @staticmethod
    def _verify_index(record: JournalReadRecord, experience: Experience) -> None:
        fields = {
            "conversation_id": experience.conversation_id,
            "request_id": experience.request_id,
            "source": experience.source,
            "role": experience.role,
            "experience_kind": experience.kind.value,
        }
        for key, value in fields.items():
            indexed = record.properties.get(key)
            if indexed is not None and indexed != value:
                raise CorruptExperienceStore("transcript occurrence index disagrees")

    def _message(
        self, record: JournalReadRecord, conversation_id: str
    ) -> ConversationUtterance | None:
        experience, receipt = self._read_occurrence(record.event_id)
        self._verify_index(record, experience)
        if receipt.sequence != record.sequence:
            raise CorruptExperienceStore("transcript sequence disagrees")
        if (
            experience.conversation_id != conversation_id
            or experience.source != "hermes"
        ):
            return None
        role: Literal["user", "assistant"]
        if experience.kind == ExperienceKind.OBSERVATION and experience.role == "user":
            role = "user"
        elif (
            experience.kind == ExperienceKind.OUTPUT and experience.role == "assistant"
        ):
            role = "assistant"
        else:
            return None
        content = experience.content
        payload = content.get("payload", content) if isinstance(content, dict) else None
        if not isinstance(payload, dict):
            if receipt.event_id.startswith("followup-output:"):
                raise CorruptExperienceStore(
                    "follow-up utterance lacks retained payload"
                )
            return None
        text = payload.get("text")
        kind: Literal["foreground", "followup"] = "foreground"
        action_id = None
        decision_id = None
        decision_digest = None
        if "followup_action_id" in payload or receipt.event_id.startswith(
            "followup-output:"
        ):
            raw_id = payload.get("followup_action_id")
            if role != "assistant" or not isinstance(raw_id, str) or not raw_id:
                raise CorruptExperienceStore(
                    "follow-up utterance lacks action provenance"
                )
            action_id = raw_id
            occurrence, action_receipt = self._read_occurrence(action_id)
            action = FollowupCommunicationSelector.verify_action(
                occurrence, action_receipt
            )
            realization = verify_followup_output(
                action, action_receipt, experience, receipt
            )
            kind = "followup"
            text = realization.text
            decision_id = realization.decision_id
            decision_digest = realization.decision_digest
        elif role == "assistant":
            recorded_id = payload.get("language_decision_id")
            recorded_digest = payload.get("language_decision_digest")
            # An ordinary output's actual text remains available if its optional
            # claimed decision provenance is malformed or missing its link.
            if (
                isinstance(recorded_id, str)
                and 1 <= len(recorded_id) <= 512
                and recorded_id.strip()
                and recorded_id in experience.related_event_ids
                and isinstance(recorded_digest, str)
                and re.fullmatch(r"[0-9a-f]{64}", recorded_digest)
            ):
                decision_id = recorded_id
                decision_digest = recorded_digest
        if not isinstance(text, str):
            # Diagnostic records remain queryable as evidence, but without
            # actual utterance text there is no conversational message to replay.
            return None
        try:
            return ConversationUtterance(
                event_id=receipt.event_id,
                life_id=receipt.life_id,
                conversation_id=experience.conversation_id,
                request_id=experience.request_id,
                sequence=receipt.sequence,
                role=role,
                text=text,
                occurred_at=experience.occurred_at,
                kind=kind,
                action_id=action_id,
                decision_id=decision_id,
                decision_digest=decision_digest,
            )
        except ValueError as error:
            raise CorruptExperienceStore("invalid retained message identity") from error

    def page(
        self,
        conversation_id: str,
        *,
        after_sequence: int = 0,
        limit: int = 50,
        time_budget: float | None = None,
    ) -> ConversationMessagePage:
        """Finish at least one candidate, then yield a verified prefix if due."""
        deadline = monotonic() + time_budget if time_budget is not None else None
        self.check_readable(conversation_id)
        page = self._journal.inspect_conversation_messages(
            self.life_id, conversation_id, after_sequence=after_sequence, limit=limit
        )
        if page is None:
            raise CorruptExperienceStore("active life absent from conversation journal")
        if page.high_watermark > self.check_readable(conversation_id):
            # Journal completion can precede publication of its in-memory receipt.
            raise AdmissionInProgress("transcript completion in progress")
        cached = (
            self._cache.lookup(self.life_id, conversation_id, page.records)
            if self._cache is not None
            else {}
        )
        verified = []
        messages = []
        next_sequence = page.next_sequence
        for index, record in enumerate(page.records):
            message = cached.get(record.sequence)
            if message is None:
                message = self._message(record, conversation_id)
                if message is not None:
                    verified.append((record, message))
            if message is not None:
                messages.append(message)
            # Even a legacy record filtered out by _message has been examined.
            # Never jump to the high watermark over an unexamined candidate.
            if (
                deadline is not None
                and index + 1 < len(page.records)
                and monotonic() >= deadline
            ):
                next_sequence = record.sequence
                break
        if self._cache is not None:
            self._cache.remember(verified)
        try:
            self.check_readable(conversation_id)
        except AdmissionInProgress:
            # A new admission cannot change the verified prefix. Keep it for
            # the poller, which checks readability again before handing it out.
            # Lost ownership and failed writes still propagate.
            pass
        return ConversationMessagePage(
            life_id=self.life_id,
            conversation_id=conversation_id,
            through_sequence=page.high_watermark,
            next_sequence=(
                next_sequence if next_sequence is not None else page.high_watermark
            ),
            has_more=next_sequence is not None,
            messages=tuple(messages),
        )
