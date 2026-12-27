"""One background initializer for Sophia's vector-backed graph consumers."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from logos_hcg.sync import HCGMilvusSync

    from sophia.ingestion.proposal_processor import ProposalProcessor

logger = logging.getLogger(__name__)


class GraphNotReady(RuntimeError):
    """Retain work that could not start while the vector client initializes."""

    def __init__(self, ready: asyncio.Event) -> None:
        super().__init__("Vector-backed graph processing is pending")
        self.ready = ready


@dataclass(frozen=True)
class GraphServices:
    milvus: HCGMilvusSync
    processor: ProposalProcessor


class GraphStartup:
    """Publish the processor and maintenance client together after setup."""

    def __init__(self, initialize: Callable[[], GraphServices]) -> None:
        self._initialize = initialize
        self._services: GraphServices | None = None
        self._started = monotonic()
        self._stop = asyncio.Event()
        self._ready = asyncio.Event()
        self._task = asyncio.create_task(self._warm_up(), name="graph-startup")

    @property
    def phase(self) -> str:
        if self._stop.is_set():
            return "unavailable"
        if self._services is not None:
            return "ready"
        return "warming_up" if monotonic() - self._started < 60 else "unavailable"

    def require(self) -> GraphServices:
        services = self._services
        if services is None or self._stop.is_set():
            raise GraphNotReady(self._ready)
        return services

    async def _warm_up(self) -> None:
        delay = 1
        while not self._stop.is_set():
            try:
                services = await asyncio.to_thread(self._initialize)
            except Exception as error:
                logger.warning(
                    "Graph setup failed (%s). Retrying in %ds.",
                    type(error).__name__,
                    delay,
                )
                try:
                    await asyncio.wait_for(self._stop.wait(), timeout=delay)
                except TimeoutError:
                    delay = min(10, delay * 2)
                continue
            if self._stop.is_set():
                await asyncio.to_thread(services.milvus.disconnect)
                return
            self._services = services
            self._ready.set()
            logger.info("Vector-backed graph processing ready")
            return

    async def close(self) -> None:
        # Join the synchronous call before releasing its shared Milvus alias.
        self._stop.set()
        await self._task
        if self._services is not None:
            services, self._services = self._services, None
            await asyncio.to_thread(services.milvus.disconnect)
