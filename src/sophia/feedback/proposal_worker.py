"""Reliable FIFO delivery through the owned Sophia conversation coordinator."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from time import monotonic
from typing import TYPE_CHECKING

from logos_observability.cognition import (
    Availability,
    CognitiveCorrelation,
    ContextDetail,
    DeliveryDetail,
    EvidenceReference,
)
from opentelemetry import metrics, trace
from opentelemetry.trace import StatusCode

from sophia.operational_inspection import OperationalInspectionRecorder
from sophia.feedback.proposal_queue import Claim, ProposalQueue
from sophia.ingestion.graph_startup import GraphNotReady
from sophia.ingestion.delivery_errors import InvalidDelivery

if TYPE_CHECKING:
    from sophia.ingestion.conversation_delivery import (
        ConversationDeliveryCoordinator,
        DeliveryOutcome,
    )

logger = logging.getLogger(__name__)
tracer = trace.get_tracer(__name__)
meter = metrics.get_meter(__name__)
_delivery_duration = meter.create_histogram(
    "sophia.delivery.duration",
    unit="ms",
    description="Claim processing attempt duration",
)


@dataclass(frozen=True)
class _DeliveryObservation:
    correlation: CognitiveCorrelation
    detail: DeliveryDetail
    availability: Availability
    references: tuple[EvidenceReference, ...] = ()


def _identifier(value: object) -> str | None:
    """Keep exact bounded identities and omit oversized or malformed metadata."""
    return value if isinstance(value, str) and 0 < len(value) <= 512 else None


class ProposalWorker:
    """Keep a claim recoverable until its durable experience and graph effects finish."""

    def __init__(
        self,
        queue: ProposalQueue,
        coordinator: ConversationDeliveryCoordinator,
        context_ttl: int = 3600,
        error_backoff: float = 1.0,
        *,
        inspection: OperationalInspectionRecorder | None = None,
        graph_queue: ProposalQueue | None = None,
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
        self._inspection = inspection
        self._graph_queue = graph_queue
        self._observation: _DeliveryObservation | None = None

    def _observe_claim(self, claim: Claim) -> None:
        if self._inspection is None:
            return
        try:
            message = claim.message or {}
            # Claim metadata is pre-validation. Raw messages never enter the recorder.
            self._observation = _DeliveryObservation(
                correlation=CognitiveCorrelation(
                    event_id=_identifier(message.get("event_id")),
                    conversation_id=_identifier(message.get("conversation_id")),
                    request_id=_identifier(message.get("request_id")),
                ),
                detail=DeliveryDetail(
                    status="claimed", queue_event_id=_identifier(message.get("id"))
                ),
                availability="partial",
            )
            self._observe_delivery("claimed")
        except Exception:
            self._inspection.note_drop()

    def _observe_processed(self, outcome: DeliveryOutcome) -> None:
        if self._inspection is None:
            return
        try:
            delivery, receipt = outcome.delivery, outcome.receipt
            event_id = _identifier(delivery.event_id)
            conversation_id = _identifier(delivery.conversation_id)
            request_id = _identifier(delivery.request_id)
            # Candidate links survive independently of which quotes reach a reply.
            references = []
            if event_id:
                references.append(
                    EvidenceReference(
                        kind="occurrence",
                        id=receipt.event_id,
                        life_id=receipt.life_id,
                        digest=receipt.whole_digest,
                        relation="admitted",
                    )
                )
                for earlier in outcome.associations[:3]:
                    if _identifier(earlier.event_id):
                        references.append(
                            EvidenceReference(
                                kind="occurrence",
                                id=earlier.event_id,
                                life_id=earlier.life_id,
                                digest=earlier.whole_digest,
                                relation="associated",
                            )
                        )
            self._observation = _DeliveryObservation(
                correlation=CognitiveCorrelation(
                    life_id=receipt.life_id,
                    event_id=event_id,
                    conversation_id=conversation_id,
                    request_id=request_id,
                    sequence=receipt.sequence,
                    occurred_at=delivery.occurred_at,
                    produced_at=delivery.produced_at,
                ),
                detail=DeliveryDetail(
                    status="processed",
                    queue_event_id=_identifier(delivery.id),
                    source=_identifier(delivery.source),
                    role=_identifier(delivery.role),
                    payload_kind=delivery.experience_kind,
                    context_generation=(
                        outcome.recollection["generation"]
                        if outcome.recollection is not None
                        else delivery.generation
                    ),
                ),
                availability=(
                    "available"
                    if event_id and conversation_id and request_id
                    else "partial"
                ),
                references=tuple(references),
            )
            self._observe_delivery("processed")
            publication = outcome.language_decision
            if publication is not None:
                decision_receipt = publication.receipt
                self._inspection.record(
                    ContextDetail(
                        disposition="language_decision_projection",
                        generation=delivery.generation,
                        status=publication.status,
                    ),
                    "language_decision_" + publication.status,
                    CognitiveCorrelation(
                        life_id=decision_receipt.life_id,
                        event_id=decision_receipt.event_id,
                        conversation_id=conversation_id,
                        request_id=request_id,
                        sequence=decision_receipt.sequence,
                        occurred_at=decision_receipt.occurred_at,
                    ),
                    references=(
                        EvidenceReference(
                            kind="occurrence",
                            id=decision_receipt.event_id,
                            life_id=decision_receipt.life_id,
                            digest=decision_receipt.whole_digest,
                            relation="retained_language_decision",
                        ),
                    ),
                )
            followup = outcome.followup_communication
            if followup is not None:
                action_receipt = followup.receipt
                reference = (
                    (
                        EvidenceReference(
                            kind="occurrence",
                            id=action_receipt.event_id,
                            life_id=action_receipt.life_id,
                            digest=action_receipt.whole_digest,
                            relation="retained_followup_communication",
                        ),
                    )
                    if action_receipt is not None
                    else ()
                )
                observed = action_receipt or receipt
                self._inspection.record(
                    ContextDetail(
                        disposition="followup_communication_selection",
                        status=followup.status,
                    ),
                    "followup_communication_" + followup.status,
                    CognitiveCorrelation(
                        life_id=observed.life_id,
                        event_id=observed.event_id,
                        conversation_id=conversation_id,
                        request_id=request_id,
                        sequence=observed.sequence,
                        occurred_at=observed.occurred_at,
                    ),
                    reason=followup.reason,
                    references=reference,
                )
        except Exception:
            self._inspection.note_drop()

    def _observe_delivery(self, status: str, reason: str | None = None) -> None:
        if self._inspection is None:
            return
        try:
            observation = self._observation
            self._inspection.record(
                (
                    observation.detail.model_copy(update={"status": status})
                    if observation
                    else DeliveryDetail(status=status)
                ),
                status,
                observation.correlation if observation else None,
                reason=reason,
                references=observation.references if observation else (),
                availability=observation.availability if observation else "partial",
            )
        except Exception:
            self._inspection.note_drop()

    def _observe_context(self, status: str, reason: str | None = None) -> None:
        if self._inspection is None:
            return
        try:
            observation = self._observation
            self._inspection.record(
                ContextDetail(
                    disposition=status,
                    generation=(
                        observation.detail.context_generation if observation else None
                    ),
                ),
                status,
                observation.correlation if observation else None,
                reason=reason,
                references=observation.references if observation else (),
                availability=observation.availability if observation else "partial",
            )
        except Exception:
            self._inspection.note_drop()

    def _reject_claim(self, claim: Claim, reason: str) -> bool:
        try:
            rejected = self.queue.reject(claim, reason)
        except Exception:
            self._observe_delivery("rejection_uncertain")
            raise
        self._observe_delivery("dead_lettered" if rejected else "rejection_failed")
        return rejected

    async def start(self) -> None:
        if self._stopping.is_set():
            return
        if self._graph_queue is None:
            await self._consume()
            return

        # Separate retry clocks and inspection state. Both consumers must drain
        # in-flight calls before the lifespan releases the single memory owner.
        graph = ProposalWorker(
            self._graph_queue,
            self.coordinator,
            self.context_ttl,
            self._error_backoff,
            inspection=self._inspection,
        )
        async with asyncio.TaskGroup() as workers:
            workers.create_task(graph._consume())
            try:
                await self._consume()
            finally:
                graph.stop()

    async def _consume(self) -> None:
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
        except GraphNotReady as pending:
            # The FIFO claim stays in Redis. Resume on setup completion without
            # waiting for the general delivery retry timer or another request.
            self._observe_delivery("retry_scheduled", type(pending).__name__)
            waits = [
                asyncio.create_task(pending.ready.wait()),
                asyncio.create_task(self._stopping.wait()),
            ]
            try:
                await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for task in waits:
                    task.cancel()
                await asyncio.gather(*waits, return_exceptions=True)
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
                self._observe_delivery("retry_scheduled", type(error).__name__)
                try:
                    await asyncio.wait_for(self._stopping.wait(), timeout=delay)
                except TimeoutError:
                    pass
            else:
                self._observe_delivery("interrupted", type(error).__name__)
        else:
            self._failures = 0
            self._active_event_id = None
            self._observation = None

    def _process_claim(self) -> None:
        self._observation = None
        # The durable continuing-memory owner is the exclusive consumer. Do not
        # move a claim if that ownership is unavailable or has been fenced out.
        self.coordinator.ensure_ready()
        if not self._recovered:
            self.queue.recover_abandoned()
            self._recovered = True
        claim = self.queue.claim(timeout=1)
        if claim is None:
            return
        self._observe_claim(claim)
        if claim.message is None:
            self.coordinator.ensure_ready()
            if not self._reject_claim(claim, claim.error or "invalid delivery message"):
                raise RuntimeError("malformed delivery claim could not be rejected")
            logger.warning("Rejected malformed conversation delivery")
            return
        self._active_event_id = str(
            claim.message.get("event_id") or claim.message.get("id") or "unknown"
        )[:128]
        with tracer.start_as_current_span(
            "sophia.delivery.process",
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            started = monotonic()
            span.set_attribute("logos.event_id", self._active_event_id)
            for field in ("request_id", "conversation_id"):
                value = claim.message.get(field)
                if isinstance(value, str):
                    span.set_attribute(f"logos.{field}", value[:128])
            try:
                self._process_delivery(claim)
            except Exception as error:
                span.set_status(StatusCode.ERROR, type(error).__name__)
                raise
            finally:
                _delivery_duration.record((monotonic() - started) * 1000)

    def _process_delivery(self, claim: Claim) -> None:
        assert claim.message is not None
        claimed_at = datetime.now(UTC)
        try:
            if self._graph_queue is None:
                outcome = self.coordinator.process_message(claim.message)
            else:
                outcome = self.coordinator.process_message(
                    claim.message, defer_graph=True
                )
        except InvalidDelivery as error:
            self.coordinator.ensure_ready()
            if not self._reject_claim(claim, str(error)):
                raise RuntimeError(
                    "invalid delivery claim could not be rejected"
                ) from error
            logger.warning("Rejected invalid conversation delivery: %s", error)
            trace.get_current_span().set_status(StatusCode.ERROR, "InvalidDelivery")
            return

        if self._graph_queue is not None and outcome.delivery.kind == "proposal":
            self.coordinator.ensure_ready()
            if not self.queue.handoff(claim):
                raise RuntimeError("admitted proposal no longer owns its intake claim")
            # Graph processing records completion and publishes context only
            # after the retained proposal and all its effects are verified.
            trace.get_current_span().set_attribute("delivery.graph_deferred", True)
            return

        self._observe_processed(outcome)
        trace.get_current_span().set_attribute(
            "delivery.age_at_claim_ms",
            (claimed_at - outcome.delivery.created_at).total_seconds() * 1000,
        )
        self.coordinator.ensure_ready()
        if outcome.context is not None or outcome.recollection is not None:
            with tracer.start_as_current_span(
                "sophia.delivery.publish_context",
                record_exception=False,
                set_status_on_exception=False,
            ) as span:
                try:
                    if outcome.recollection is not None:
                        generation = outcome.recollection["generation"]
                        published = self.queue.store_recollection(
                            outcome.receipt.life_id,
                            outcome.delivery.conversation_id,
                            outcome.recollection,
                            self.context_ttl,
                        )
                    else:
                        assert outcome.context is not None
                        generation = outcome.delivery.generation
                        published = self.queue.store_context(
                            outcome.delivery.conversation_id,
                            outcome.context,
                            self.context_ttl,
                            generation=generation,
                        )
                except Exception as error:
                    self._observe_context("store_uncertain")
                    span.set_status(StatusCode.ERROR, type(error).__name__)
                    raise
                span.set_attribute("delivery.context_published", published)
                if generation is not None:
                    span.set_attribute("delivery.generation", generation)
            if published:
                self._observe_context("store_applied_or_idempotent")
            if not published:
                self._observe_context(
                    "store_refused", "generation or retained context conflict"
                )
                logger.info(
                    "Context generation not applied for delivery %s; cached generation is newer or conflicting",
                    outcome.delivery.event_id,
                )
        else:
            self._observe_context("no_context")
        self.coordinator.ensure_ready()
        try:
            acknowledged = self.queue.ack(claim)
        except Exception:
            self._observe_delivery("ack_uncertain")
            raise
        if not acknowledged:
            self._observe_delivery("ack_failed")
            raise RuntimeError(
                "durably processed delivery claim could not be acknowledged"
            )
        self._observe_delivery("acked")
        logger.info("Committed conversation delivery %s", outcome.delivery.event_id)
