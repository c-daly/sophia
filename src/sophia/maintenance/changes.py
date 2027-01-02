"""Consult AM outside the write transaction and deliver its committed changes."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from contextvars import ContextVar
from functools import wraps
import logging
from typing import Any, Protocol

from sophia.hcg_client.relationships import Evidence, Relationship
from sophia.ingestion.proposal_processing_store import OwnedTransaction

logger = logging.getLogger(__name__)


class Review(Protocol):
    @property
    def life_id(self) -> str: ...

    @property
    def owned_transaction(self) -> OwnedTransaction: ...

    def consult(self, claim: Relationship, evidence: Evidence) -> Evidence: ...

    def deliver(self) -> None: ...


_job: ContextVar[tuple[str | None, Review | None]] = ContextVar(
    "maintenance_review", default=(None, None)
)


def life_id() -> str | None:
    return _job.get()[0]


def consult(claim: Relationship, evidence: Evidence) -> Evidence:
    """Recall can supply provenance. An unavailable memory supplies no evidence."""
    _, active = _job.get()
    if active:
        try:
            return active.consult(claim, evidence)
        except Exception:
            logger.exception("AM evidence unavailable during relationship review")
    return evidence


def deliver(review: Review) -> None:
    try:
        review.deliver()
    except Exception:
        # A committed change remains pending. Never replay the graph job to
        # retry admission, consolidation or acknowledgement.
        logger.exception("AM review deferred until the next delivery pass")


def after_changes(
    handler: Callable[..., None], review: Review | None, *, life: str | None = None
) -> Callable[..., None]:
    """Bind this job's life, including nested writes and partially completed jobs."""

    @wraps(handler)
    def run(*args: Any, **kwargs: Any) -> None:
        token = _job.set((review.life_id if review else life, review))
        try:
            handler(*args, **kwargs)
        finally:
            _job.reset(token)
            if review is not None:
                deliver(review)

    return run


@asynccontextmanager
async def recovery(review: Review | None, interval: float = 30) -> AsyncIterator[None]:
    """Retry unacknowledged graph events at startup and independently of Redis."""
    if review is None:
        yield
        return
    stopping = asyncio.Event()

    async def run() -> None:
        while not stopping.is_set():
            await asyncio.to_thread(deliver, review)
            try:
                await asyncio.wait_for(stopping.wait(), timeout=interval)
            except TimeoutError:
                pass

    worker = asyncio.create_task(run())
    try:
        yield
    finally:
        stopping.set()
        # A worker thread may be using the continuing memory. Join it before
        # closing the owner or its borrowed Neo4j driver.
        await worker
