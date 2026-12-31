"""Realize retained conversation actions independently of foreground delivery."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Protocol, TypeVar

import httpx
from logos_events.language import (
    MAX_REALIZATION_TEXT_CHARS,
    FollowupCommunication,
    LanguageRealization,
    LanguageRealizationRequest,
    followup_output_id,
)

from sophia.cognition.experience import (
    AdmissionReceipt,
    Experience,
    ExperienceKind,
    canonical_json,
)
from sophia.cognition.experience_service import ExperienceCoordinator
from sophia.cognition.experience_store import (
    CorruptExperienceStore,
    JournalReadPage,
    JournalReadRecord,
)
from sophia.cognition.followup_communication import FollowupCommunicationSelector

logger = logging.getLogger(__name__)
_T = TypeVar("_T")
# A JSON string can escape one Unicode code point as two UTF-16 escape sequences.
_MAX_RESPONSE_BYTES = MAX_REALIZATION_TEXT_CHARS * 12 + 16_384


class FollowupJournal(Protocol):
    def inspect_entry(
        self, life_id: str, event_id: str
    ) -> JournalReadRecord | None: ...

    def inspect_pending_followups(
        self, life_id: str, *, after_sequence: int = 0, limit: int = 16
    ) -> JournalReadPage | None: ...


def _verify_realization(
    action: FollowupCommunication, realization: LanguageRealization
) -> None:
    if (
        realization.decision_id != action.decision.decision_id
        or realization.decision_digest != action.decision.digest()
    ):
        raise ValueError("Hermes realization disagrees with selected meaning")


def _output_experience(
    action: FollowupCommunication,
    realization: LanguageRealization,
    observed_at: datetime,
) -> Experience:
    _verify_realization(action, realization)
    if observed_at < action.selected_at:
        raise ValueError("observed realization predates communication selection")
    decision = action.decision
    return Experience(
        life_id=decision.life_id,
        event_id=followup_output_id(action.action_id),
        conversation_id=decision.conversation_id,
        request_id=decision.request_id,
        kind=ExperienceKind.OUTPUT,
        source="hermes",
        role="assistant",
        occurred_at=observed_at,
        # The stateless reply does not supply a renderer-side production time.
        related_event_ids=(
            action.action_id,
            decision.decision_id,
            action.foreground_output_event_id,
            decision.user_event_id,
        ),
        content_json=canonical_json(
            {
                "payload": {
                    "text": realization.text,
                    "followup_action_id": action.action_id,
                    "followup_action_digest": action.digest(),
                    "language_decision_id": realization.decision_id,
                    "language_decision_digest": realization.decision_digest,
                    "renderer_version": realization.renderer_version,
                    "realization_version": realization.version,
                },
                "generation": None,
            }
        ),
    )


def verify_followup_output(
    action: FollowupCommunication,
    action_receipt: AdmissionReceipt,
    output: Experience,
    receipt: AdmissionReceipt,
) -> LanguageRealization:
    """Verify that a retained output is the actual realization of its action."""
    content = output.content
    payload = content.get("payload") if isinstance(content, dict) else None
    if not isinstance(payload, dict):
        raise CorruptExperienceStore("invalid retained realization payload")
    try:
        realization = LanguageRealization.model_validate(
            {
                "version": payload.get("realization_version"),
                "decision_id": payload.get("language_decision_id"),
                "decision_digest": payload.get("language_decision_digest"),
                "renderer_version": payload.get("renderer_version"),
                "text": payload.get("text"),
            }
        )
        expected = _output_experience(action, realization, output.occurred_at)
    except ValueError as error:
        raise CorruptExperienceStore("invalid retained realization") from error
    if (
        receipt.sequence <= action_receipt.sequence
        or output != expected
        or (receipt.life_id, receipt.event_id) != (output.life_id, output.event_id)
        or (action_receipt.life_id, action_receipt.event_id)
        != (action.decision.life_id, action.action_id)
    ):
        raise CorruptExperienceStore("retained realization disagrees with its action")
    return realization


async def _owner_call(operation: Callable[[], _T]) -> _T:
    """Join owner I/O before cancellation can let lifespan close the owner."""
    task = asyncio.create_task(asyncio.to_thread(operation))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await task
        raise


class FollowupCommunicationWorker:
    """Reconcile pending durable communication actions with Hermes asynchronously.

    The journal is the outbox. Its completed output identity suppresses repeat
    realization; no foreground call or transient Redis notification is required.
    Each cycle attempts a bounded page, rotating past temporarily failed actions.
    """

    def __init__(
        self,
        experiences: ExperienceCoordinator,
        journal: FollowupJournal,
        selector: FollowupCommunicationSelector,
        *,
        hermes_url: str,
        hermes_token: str,
        timeout: float = 10.0,
        poll_interval: float = 1.0,
        batch_size: int = 16,
    ) -> None:
        if not hermes_url or not hermes_token:
            raise ValueError("Hermes realization URL and token are required")
        if timeout <= 0 or poll_interval <= 0 or not 1 <= batch_size <= 100:
            raise ValueError("invalid communication worker limits")
        self._experiences = experiences
        self._journal = journal
        self._selector = selector
        self._endpoint = hermes_url.rstrip("/") + "/language/realize"
        self._token = hermes_token
        self._timeout = timeout
        self._poll_interval = poll_interval
        self._batch_size = batch_size
        self._after_sequence = 0
        self._stopping = asyncio.Event()

    def stop(self) -> None:
        self._stopping.set()

    def _existing_output(
        self, action: FollowupCommunication, action_receipt: AdmissionReceipt
    ) -> AdmissionReceipt | None:
        entry = self._journal.inspect_entry(
            action.decision.life_id, followup_output_id(action.action_id)
        )
        if entry is None:
            return None
        output, receipt = self._experiences.read_committed_occurrence(entry)
        verify_followup_output(action, action_receipt, output, receipt)
        return receipt

    def _prepare(
        self, record: JournalReadRecord
    ) -> tuple[FollowupCommunication, AdmissionReceipt] | None:
        # Restore any ambiguous prior admission before deciding whether to call
        # Hermes. A completed output is returned locally, never rendered again.
        self._experiences.ensure_ready()
        retained = self._selector.read_action(record.event_id)
        if retained is None:
            raise CorruptExperienceStore("pending follow-up action disappeared")
        action, receipt = retained
        if receipt.sequence != record.sequence:
            raise CorruptExperienceStore("pending follow-up action changed sequence")
        if self._existing_output(action, receipt) is not None:
            return None
        return action, receipt

    def _scan(self) -> JournalReadPage | None:
        # The preceding attempt may have completed its journal entry but lost
        # the acknowledgement. Restore its active representation even when the
        # pending query would no longer return that action.
        if not self._experiences.available:
            self._experiences.ensure_ready()
        return self._journal.inspect_pending_followups(
            self._experiences.life_id,
            after_sequence=self._after_sequence,
            limit=self._batch_size,
        )

    async def _realize(
        self, client: httpx.AsyncClient, action: FollowupCommunication
    ) -> tuple[LanguageRealization, datetime]:
        request = LanguageRealizationRequest(
            decision_json=action.decision.canonical_json()
        )
        body = bytearray()
        # Bound the complete request even when a peer repeatedly sends partial data.
        async with asyncio.timeout(self._timeout):
            async with client.stream(
                "POST",
                self._endpoint,
                content=request.model_dump_json(),
                headers={
                    "Authorization": f"Bearer {self._token}",
                    "Content-Type": "application/json",
                },
            ) as response:
                response.raise_for_status()
                async for chunk in response.aiter_bytes():
                    body.extend(chunk)
                    if len(body) > _MAX_RESPONSE_BYTES:
                        raise ValueError(
                            "Hermes realization response exceeds wire limit"
                        )
        observed_at = datetime.now(timezone.utc)
        realization = LanguageRealization.model_validate_json(body)
        _verify_realization(action, realization)
        return realization, observed_at

    def _retain_output(
        self,
        action: FollowupCommunication,
        action_receipt: AdmissionReceipt,
        realization: LanguageRealization,
        observed_at: datetime,
    ) -> AdmissionReceipt:
        self._experiences.ensure_ready()
        previous = self._existing_output(action, action_receipt)
        if previous is not None:
            return previous
        output = _output_experience(action, realization, observed_at)
        receipt = self._experiences.admit(output)
        self._experiences.verify_admission(
            output, receipt, inspect=self._journal.inspect_entry
        )
        verify_followup_output(action, action_receipt, output, receipt)
        return receipt

    async def run_once(self, client: httpx.AsyncClient) -> int:
        """Attempt one page and return the number of newly retained outputs."""
        page = await _owner_call(self._scan)
        if page is None:
            raise CorruptExperienceStore(
                "active life absent from communication journal"
            )
        completed = 0
        failures = 0
        last_error: str | None = None
        for record in page.records:
            if self._stopping.is_set():
                break
            self._after_sequence = record.sequence
            try:
                prepared = await _owner_call(lambda: self._prepare(record))
                if prepared is None:
                    continue
                action, receipt = prepared
                realization, observed_at = await self._realize(client, action)
                await _owner_call(
                    lambda: self._retain_output(
                        action, receipt, realization, observed_at
                    )
                )
                completed += 1
            except Exception as error:
                failures += 1
                last_error = type(error).__name__
        if page.next_sequence is None:
            self._after_sequence = 0
        if failures:
            logger.warning(
                "Follow-up realization left %d actions pending (%s)",
                failures,
                last_error,
            )
        return completed

    async def start(self) -> None:
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            while not self._stopping.is_set():
                try:
                    await self.run_once(client)
                except Exception as error:
                    logger.warning(
                        "Follow-up realization scan failed (%s)", type(error).__name__
                    )
                try:
                    await asyncio.wait_for(
                        self._stopping.wait(), timeout=self._poll_interval
                    )
                except TimeoutError:
                    pass
