"""Application-facing experience admission and lifespan ownership."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable, Collection
from concurrent.futures import ThreadPoolExecutor, wait
from typing import Any, TypeVar

import torch
from neo4j import ManagedTransaction
from opentelemetry import trace
from opentelemetry.trace import StatusCode

from sophia.cognition.continuing_memory import ContinuingMemory
from sophia.cognition.experience import (
    CODEC_VERSION,
    AdmissionReceipt,
    DecodedExperience,
    EncodedExperience,
    Experience,
    ExperienceDecoder,
    ExperienceEncoder,
    RecalledOccurrence,
)
from sophia.cognition.experience_store import (
    CorruptExperienceStore,
    JournalReadRecord,
    Neo4jExperienceStore,
    OwnershipError,
)
from sophia.operational_inspection import OperationalInspectionRecorder

logger = logging.getLogger(__name__)
tracer = trace.get_tracer(__name__)
_T = TypeVar("_T")


class ExperienceCoordinator:
    """Coordinate the typed experience path through encoder, owner and decoder."""

    def __init__(
        self,
        memory: ContinuingMemory,
        encoder: ExperienceEncoder,
        decoder: ExperienceDecoder,
    ) -> None:
        self._memory = memory
        self._encoder = encoder
        self._decoder = decoder

    @property
    def life_id(self) -> str:
        return self._memory.life_id

    @property
    def available(self) -> bool:
        return self._memory.available

    def check_readable(self, *, transcript: str | None = None) -> int:
        return self._memory.check_readable(transcript=transcript)

    def ensure_ready(self) -> None:
        self._memory.ensure_ready()

    def intake_busy(self, busy: bool) -> None:
        self._memory.intake_busy(busy)

    def has_admitted(self, event_id: str) -> bool:
        return self._memory.has_admitted(event_id)

    def admitted_receipt(self, experience: Experience) -> AdmissionReceipt:
        """Verify an exact admitted envelope without appending a second time."""
        receipt = self._memory.admitted_receipt(experience.event_id)
        self.verify_admission(experience, receipt)
        return receipt

    def prepare(self, experience: Experience) -> EncodedExperience:
        """Prepare immutable rows without touching the owner, clock or journal."""
        return self._encoder.encode(experience)

    def run_owned_transaction(
        self, operation: Callable[[ManagedTransaction], _T]
    ) -> _T:
        return self._memory.run_owned_transaction(operation)

    def admit(
        self, experience: Experience, cues: torch.Tensor | None = None
    ) -> AdmissionReceipt:
        return self.admit_prepared(self._encoder.encode(experience, cues))

    def admit_prepared(self, encoded: EncodedExperience) -> AdmissionReceipt:
        experience = encoded.experience
        with tracer.start_as_current_span(
            "sophia.memory.admit",
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            span.set_attribute("logos.event_id", experience.event_id)
            span.set_attribute("logos.request_id", experience.request_id[:128])
            try:
                return self._memory.admit(encoded)
            except Exception as error:
                span.set_status(StatusCode.ERROR, type(error).__name__)
                raise

    def goal(self, wanted: Experience, need: torch.Tensor) -> DecodedExperience:
        """Bind and read back the wanted material, a future instant and its need."""
        receipt = self._memory.admit_goal(wanted, need)
        return self.readback(receipt)

    def review_changes(self, receipts: list[AdmissionReceipt]) -> int:
        """Ask AM which changed occurrences participate in reusable groupings."""
        with tracer.start_as_current_span("sophia.memory.review_changes") as span:
            count = self._memory.consolidated_count(receipts)
            span.set_attribute("memory.changed", len(receipts))
            span.set_attribute("memory.grouped", count)
            return count

    def associate(
        self,
        receipt: AdmissionReceipt,
        *,
        conversation_id: str | None = None,
        cues: torch.Tensor | None = None,
    ) -> tuple[AdmissionReceipt, ...]:
        """Keep spontaneous associations available separately from grounded evidence."""
        with tracer.start_as_current_span(
            "sophia.memory.associate",
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            try:
                related = (
                    self._memory.associate(receipt)
                    if cues is None
                    else self._memory.associate(receipt, cues=cues)
                )
            except Exception as error:
                span.set_status(StatusCode.ERROR, type(error).__name__)
                raise
            span.set_attribute("memory.association_count", len(related))
            if conversation_id is not None:
                related = tuple(
                    prior for prior in related if prior.in_conversation(conversation_id)
                )
            return related

    def recall(self, cues: torch.Tensor) -> tuple[DecodedExperience, ...]:
        with tracer.start_as_current_span(
            "sophia.memory.recall",
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            try:
                occurrences = self._memory.recall(cues)
            except Exception as error:
                span.set_status(StatusCode.ERROR, type(error).__name__)
                raise
            span.set_attribute("memory.recalled_count", len(occurrences))
        with tracer.start_as_current_span(
            "sophia.memory.decode",
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            try:
                return tuple(self._decoder.decode(item) for item in occurrences)
            except Exception as error:
                span.set_status(StatusCode.ERROR, type(error).__name__)
                raise

    def readback(self, receipt: AdmissionReceipt) -> DecodedExperience:
        """Decode the actual retained occurrence addressed by a durable receipt."""
        return self._decoder.decode(self._memory.readback(receipt))

    def readback_for_recollection(
        self,
        receipts: tuple[AdmissionReceipt, ...],
        cached: Collection[int],
        pool: ThreadPoolExecutor | None,
    ) -> dict[int, Experience]:
        """Verify every receipt in order, then decode only detached cache misses."""
        missing = []
        for receipt in receipts:
            # A cached quote never vouches for live ownership or intact vectors.
            retained = self._memory.readback(receipt)
            if receipt.sequence not in cached:
                missing.append(retained)
        if pool is None or len(missing) < 2:
            return {
                item.receipt.sequence: self._decoder.decode(item).experience
                for item in missing
            }
        pending = {}
        try:
            for item in missing:
                pending[item.receipt.sequence] = pool.submit(self._decoder.decode, item)
            return {seq: work.result().experience for seq, work in pending.items()}
        finally:
            # A failed decode must not leave work behind for the next delivery.
            wait(pending.values())

    def verify_admission(
        self,
        expected: Experience,
        receipt: AdmissionReceipt,
        *,
        inspect: Callable[[str, str], JournalReadRecord | None] | None = None,
    ) -> None:
        """Check a known write against retained rows without decoding it for a test."""
        if inspect is not None:
            entry = inspect(expected.life_id, expected.event_id)
            if entry is None or self._committed_entry(entry) != (expected, receipt):
                raise CorruptExperienceStore("journal disagrees with admission")
        # readback verifies active ownership, both wholes, members, cues and time.
        retained = self._memory.readback(receipt)
        if receipt.source_digest is None or receipt.codec_version != CODEC_VERSION:
            # A retry against an older receipt needs the actual content.
            matches = self._decoder.decode(retained).experience == expected
        else:
            matches = (
                receipt.source_digest == expected.source_digest()
                and receipt.provenance == expected.split_material()[1]
            )
        if not matches:
            raise CorruptExperienceStore("retained admission disagrees with source")

    def _committed_entry(
        self, entry: JournalReadRecord
    ) -> tuple[Experience, AdmissionReceipt]:
        if entry.receipt is None or entry.payload is None:
            raise CorruptExperienceStore("required occurrence is not committed")
        try:
            receipt = AdmissionReceipt.model_validate_json(entry.receipt)
            journal_experience = Experience.from_wire_text(
                json.loads(entry.payload)["experience"]
            )
        except (KeyError, TypeError, ValueError) as error:
            raise CorruptExperienceStore(
                "invalid retained experience record"
            ) from error
        if (receipt.life_id, receipt.event_id, receipt.sequence) != (
            self.life_id,
            entry.event_id,
            entry.sequence,
        ):
            raise CorruptExperienceStore("retained receipt identity disagrees")
        return journal_experience, receipt

    def read_committed_occurrence(
        self, entry: JournalReadRecord
    ) -> tuple[Experience, AdmissionReceipt]:
        """Verify journal identity and actual retained material in the active life."""
        journal_experience, receipt = self._committed_entry(entry)
        decoded = self.readback(receipt)
        if decoded.experience != journal_experience:
            raise CorruptExperienceStore("retained experience disagrees with journal")
        return decoded.experience, receipt

    def readback_with_vectors(
        self, receipt: AdmissionReceipt
    ) -> tuple[DecodedExperience, RecalledOccurrence]:
        """Decode the same verified retained occurrence whose vectors are inspected."""
        retained = self._memory.readback(receipt)
        return self._decoder.decode(retained), retained


class ExperienceService:
    """Retain and shut down the continuing owner across the service lifespan."""

    def __init__(self, memory: ContinuingMemory) -> None:
        self._memory = memory
        self.coordinator = ExperienceCoordinator(
            memory, ExperienceEncoder(), ExperienceDecoder()
        )
        self._closing: asyncio.Task[None] | None = None

    @classmethod
    async def start(
        cls,
        driver: Any,
        database: str,
        life_id: str,
        *,
        checkpoint_interval: int = 64,
        inspection: OperationalInspectionRecorder | None = None,
    ) -> ExperienceService:
        store = Neo4jExperienceStore(driver, database)
        # A crashed process leaves a lease until the database clock expires it.
        # Permit a replacement to restore the same life without manual intervention.
        deadline = asyncio.get_running_loop().time() + store.lease_seconds + 1
        while True:
            opening = asyncio.create_task(
                asyncio.to_thread(
                    ContinuingMemory,
                    store,
                    life_id,
                    checkpoint_interval=checkpoint_interval,
                    inspection=inspection,
                )
            )
            try:
                memory = await asyncio.shield(opening)
            except OwnershipError:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    raise
                logger.info("Waiting for previous experiential memory writer lease")
                await asyncio.sleep(min(1.0, remaining))
            except asyncio.CancelledError:
                # Do not strand a claimed life if startup is cancelled during restore.
                try:
                    memory = await opening
                    await asyncio.to_thread(memory.close)
                finally:
                    raise
            else:
                return cls(memory)

    async def _shutdown(self) -> None:
        await asyncio.to_thread(self._memory.close)

    async def close(self) -> None:
        if self._closing is None:
            self._closing = asyncio.create_task(self._shutdown())
        elif self._closing.done():
            return
        try:
            await asyncio.shield(self._closing)
        except asyncio.CancelledError:
            try:
                await asyncio.shield(self._closing)
            finally:
                raise
