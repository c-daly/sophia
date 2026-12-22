"""Application-facing experience admission and lifespan ownership."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import torch

from sophia.cognition.continuing_memory import ContinuingMemory
from sophia.cognition.experience import (
    AdmissionReceipt,
    DecodedExperience,
    Experience,
    ExperienceDecoder,
    ExperienceEncoder,
)
from sophia.cognition.experience_store import Neo4jExperienceStore, OwnershipError

logger = logging.getLogger(__name__)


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

    def admit(
        self, experience: Experience, cues: torch.Tensor | None = None
    ) -> AdmissionReceipt:
        return self._memory.admit(self._encoder.encode(experience, cues))

    def recall(self, cues: torch.Tensor) -> tuple[DecodedExperience, ...]:
        return tuple(
            self._decoder.decode(occurrence) for occurrence in self._memory.recall(cues)
        )


class ExperienceService:
    """Retain the owner for the whole lifespan and renew its durable writer lease."""

    def __init__(self, memory: ContinuingMemory, *, heartbeat_seconds: float) -> None:
        self._memory = memory
        self.coordinator = ExperienceCoordinator(
            memory, ExperienceEncoder(), ExperienceDecoder()
        )
        self._heartbeat_seconds = heartbeat_seconds
        self._stop = asyncio.Event()
        self._closing: asyncio.Task[None] | None = None
        self._heartbeat = asyncio.create_task(self._maintain_lease())

    @classmethod
    async def start(
        cls, driver: Any, database: str, life_id: str, *, checkpoint_interval: int = 64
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
                return cls(memory, heartbeat_seconds=store.lease_seconds / 3)

    async def _maintain_lease(self) -> None:
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(
                    self._stop.wait(), timeout=self._heartbeat_seconds
                )
            except TimeoutError:
                try:
                    await asyncio.to_thread(self._memory.renew)
                except Exception:
                    logger.exception(
                        "Continuing experiential memory lease renewal failed"
                    )

    async def _shutdown(self) -> None:
        self._stop.set()
        try:
            await self._heartbeat
        finally:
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
