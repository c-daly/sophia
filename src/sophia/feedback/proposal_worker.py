"""Reliable FIFO delivery through the owned Sophia conversation coordinator."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from sophia.feedback.proposal_queue import ProposalQueue
from sophia.ingestion.delivery_errors import InvalidDelivery

if TYPE_CHECKING:
    from sophia.ingestion.conversation_delivery import ConversationDeliveryCoordinator

logger = logging.getLogger(__name__)


class ProposalWorker:
    """Keep a claim recoverable until its durable experience and graph effects finish."""

    def __init__(
        self,
        queue: ProposalQueue,
        coordinator: ConversationDeliveryCoordinator,
        context_ttl: int = 3600,
        error_backoff: float = 1.0,
    ) -> None:
        if error_backoff <= 0:
            raise ValueError("error backoff must be positive")
        self.queue = queue
        self.coordinator = coordinator
        self.context_ttl = context_ttl
        self._error_backoff = error_backoff
        self._failures = 0
        self._running = False
        self._stopping = asyncio.Event()
        self._recovered = False
        self._active_event_id: str | None = None

    async def start(self) -> None:
        if self._stopping.is_set():
            return
        self._running = True
        self._recovered = False
        logger.info("Proposal delivery worker started")
        try:
            while self._running:
                await self._process_one()
        finally:
            self._running = False

    def stop(self) -> None:
        self._running = False
        self._stopping.set()
        logger.info("Proposal delivery worker stopping")

    async def _process_one(self) -> None:
        # Thread cancellation cannot undo a Redis claim or a graph transaction.
        # Finish the in-flight synchronous operation before lifespan teardown.
        operation = asyncio.create_task(asyncio.to_thread(self._process_claim))
        try:
            await asyncio.shield(operation)
        except asyncio.CancelledError:
            try:
                await operation
            finally:
                raise
        except Exception as error:
            self._failures += 1
            delay = min(30.0, self._error_backoff * 2 ** min(self._failures - 1, 5))
            logger.warning(
                "Proposal delivery %s interrupted (%s); retained claim will retry in %.1fs",
                self._active_event_id or "queue",
                type(error).__name__,
                delay,
            )
            if self._running:
                try:
                    await asyncio.wait_for(self._stopping.wait(), timeout=delay)
                except TimeoutError:
                    pass
        else:
            self._failures = 0
            self._active_event_id = None

    def _process_claim(self) -> None:
        # The durable continuing-memory owner is the exclusive consumer. Do not
        # move a claim if that ownership is unavailable or has been fenced out.
        self.coordinator.ensure_ready()
        if not self._recovered:
            self.queue.recover_abandoned()
            self._recovered = True
        claim = self.queue.claim(timeout=1)
        if claim is None:
            return
        if claim.message is None:
            self.coordinator.ensure_ready()
            if not self.queue.reject(claim, claim.error or "invalid delivery message"):
                raise RuntimeError("malformed delivery claim could not be rejected")
            logger.warning("Rejected malformed conversation delivery")
            return
        self._active_event_id = str(
            claim.message.get("event_id") or claim.message.get("id") or "unknown"
        )[:128]
        try:
            outcome = self.coordinator.process_message(claim.message)
        except InvalidDelivery as error:
            self.coordinator.ensure_ready()
            if not self.queue.reject(claim, str(error)):
                raise RuntimeError(
                    "invalid delivery claim could not be rejected"
                ) from error
            logger.warning("Rejected invalid conversation delivery: %s", error)
            return

        self.coordinator.ensure_ready()
        if outcome.context is not None:
            published = self.queue.store_context(
                outcome.delivery.conversation_id,
                outcome.context,
                self.context_ttl,
                generation=outcome.delivery.generation,
            )
            if not published:
                logger.info(
                    "Context generation not applied for delivery %s; cached generation is newer or conflicting",
                    outcome.delivery.event_id,
                )
        self.coordinator.ensure_ready()
        if not self.queue.ack(claim):
            raise RuntimeError(
                "durably processed delivery claim could not be acknowledged"
            )
        logger.info("Committed conversation delivery %s", outcome.delivery.event_id)
