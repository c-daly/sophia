"""Application-facing experience admission and lifespan ownership."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any, TypeVar

import torch
from neo4j import ManagedTransaction

from sophia.cognition.continuing_memory import ContinuingMemory
from sophia.cognition.experience import (
    AdmissionReceipt,
    DecodedExperience,
    Experience,
    ExperienceDecoder,
    ExperienceEncoder,
)
from sophia.cognition.experience_store import Neo4jExperienceStore, OwnershipError
from sophia.feedback.delivery_inspection import OperationalInspectionRecorder

logger = logging.getLogger(__name__)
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

    def ensure_ready(self) -> None:
        self._memory.ensure_ready()

    def run_owned_transaction(
        self, operation: Callable[[ManagedTransaction], _T]
    ) -> _T:
        return self._memory.run_owned_transaction(operation)

    def admit(
        self, experience: Experience, cues: torch.Tensor | None = None
    ) -> AdmissionReceipt:
        return self._memory.admit(self._encoder.encode(experience, cues))

    def recall(self, cues: torch.Tensor) -> tuple[DecodedExperience, ...]:
        return tuple(
            self._decoder.decode(occurrence) for occurrence in self._memory.recall(cues)
        )

    def readback(self, receipt: AdmissionReceipt) -> DecodedExperience:
        """Decode the actual retained occurrence addressed by a durable receipt."""
        return self._decoder.decode(self._memory.readback(receipt))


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
