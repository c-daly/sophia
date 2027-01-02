"""Authenticated, read-only conversation replay from Sophia's active life."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, cast

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from logos_events.language import ConversationMessagePage
from neo4j.exceptions import DriverError, Neo4jError

from sophia.api.auth import verify_token

if TYPE_CHECKING:
    from sophia.cognition.conversation_transcript import ConversationTranscript

logger = logging.getLogger(__name__)

# Leave time for the proxy to deliver a reply within its two-second poll.
_PAGE_BUDGET = 0.6
_POLL_BUDGET = 1.5
# A typical append finishes well before the HTTP retry interval of one second.
_ADMISSION_GRACE = 0.15
_ADMISSION_RECHECK = 0.01
_HANDOFF_SECONDS = 8.0
_MAX_READS = 8
_Cursor = tuple[str, int, int]
_Read = asyncio.Task[ConversationMessagePage]


class TranscriptReads:
    """Share an in-flight read only within this authenticated life and cursor.

    One retained utterance can take longer to verify than a complete HTTP poll.
    Let it finish once, even if the poller disconnects. A retry consumes the
    result. Unclaimed results expire, and ordinary reads are never cached.
    """

    def __init__(self, transcript: ConversationTranscript) -> None:
        self._transcript = transcript
        self._reads: dict[_Cursor, _Read] = {}
        self._expirations: dict[_Cursor, asyncio.TimerHandle] = {}
        self._closing: asyncio.Task[None] | None = None

    @property
    def life_id(self) -> str:
        return self._transcript.life_id

    def _forget(self, key: _Cursor, task: _Read) -> None:
        if self._reads.get(key) is task:
            del self._reads[key]
            expiry = self._expirations.pop(key, None)
            if expiry is not None:
                expiry.cancel()

    def _finished(self, key: _Cursor, task: _Read) -> None:
        if task.cancelled():
            self._forget(key, task)
            return
        # Observe exceptions even if the waiter disconnected. A late failure
        # must still reach the next poll or it can look pending forever.
        task.exception()
        if self._reads.get(key) is task:
            self._expirations[key] = task.get_loop().call_later(
                _HANDOFF_SECONDS, self._forget, key, task
            )

    async def poll(
        self, conversation_id: str, after_sequence: int, limit: int
    ) -> ConversationMessagePage | None:
        from sophia.cognition.experience_store import AdmissionInProgress

        key = (conversation_id, after_sequence, limit)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _POLL_BUDGET
        retry_until = None
        while True:
            try:
                return await self._poll_once(key, deadline)
            except AdmissionInProgress:
                # Only a live write can clear on its own. Retry within the
                # original poll budget, even if several appends overlap it.
                if retry_until is None:
                    retry_until = min(deadline, loop.time() + _ADMISSION_GRACE)
                if loop.time() + _ADMISSION_RECHECK > retry_until:
                    raise
                await asyncio.sleep(_ADMISSION_RECHECK)
                if loop.time() >= retry_until:
                    raise

    async def _poll_once(
        self, key: _Cursor, deadline: float
    ) -> ConversationMessagePage | None:
        from sophia.cognition.experience_store import OwnershipError

        conversation_id, after_sequence, _ = key
        if self._closing is not None:
            raise OwnershipError("conversation owner unavailable")
        # A handoff can predate this request by several seconds. Use a fixed
        # lower bound so that continuing writes cannot keep a poll open.
        through = self._transcript.check_readable(conversation_id)
        page = await self._read(key, deadline)
        if page is None or page.has_more or page.through_sequence >= through:
            return page
        if page.next_sequence == after_sequence:
            # A continuation must advance. Recheck a stale empty result once
            # within the original budget instead of handing out a stuck cursor.
            return await self._read(key, deadline)
        # Preserve the verified prefix. The next page must inspect everything
        # after its cursor, including any newly completed speech.
        return page.model_copy(update={"through_sequence": through, "has_more": True})

    async def _read(
        self, key: _Cursor, deadline: float
    ) -> ConversationMessagePage | None:
        from sophia.cognition.experience_store import OwnershipError

        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            return None
        conversation_id, after_sequence, limit = key
        task = self._reads.get(key)
        if task is None:
            if len(self._reads) >= _MAX_READS:
                return None
            task = asyncio.create_task(
                asyncio.to_thread(
                    self._transcript.page,
                    conversation_id,
                    after_sequence=after_sequence,
                    limit=limit,
                    time_budget=_PAGE_BUDGET,
                )
            )
            self._reads[key] = task
            task.add_done_callback(lambda read: self._finished(key, read))
        done, _ = await asyncio.wait({task}, timeout=remaining)
        if not done:
            return None
        if self._closing is not None:
            raise OwnershipError("conversation owner unavailable")
        # Keep verified pages for handoff if another append just started.
        # A failed task must be consumed exactly once, even during a write.
        if task.cancelled() or task.exception() is not None:
            self._forget(key, task)
            return task.result()
        self._transcript.check_readable(conversation_id)
        self._forget(key, task)
        return task.result()

    async def _drain(self) -> None:
        reads = tuple(self._reads.values())
        self._reads.clear()
        for expiry in self._expirations.values():
            expiry.cancel()
        self._expirations.clear()
        if reads:
            await asyncio.gather(*reads, return_exceptions=True)

    async def close(self) -> None:
        """Join outstanding thread reads before the replay driver closes."""
        if self._closing is None:
            self._closing = asyncio.create_task(self._drain())
        # Cancelling to_thread leaves the thread using the driver. All cleanup
        # paths must join the same drain, even if shutdown itself is cancelled.
        cancelled = False
        while not self._closing.done():
            try:
                await asyncio.shield(self._closing)
            except asyncio.CancelledError:
                cancelled = True
        self._closing.result()
        if cancelled:
            raise asyncio.CancelledError


router = APIRouter(
    prefix="/conversations", tags=["Conversation"], dependencies=[Depends(verify_token)]
)


@router.get(
    "/messages",
    response_model=ConversationMessagePage,
    operation_id="listConversationMessages",
)
async def messages(
    request: Request,
    response: Response,
    conversation_id: str = Query(..., min_length=1, max_length=512, pattern=r"\S"),
    life_id: str | None = Query(None, min_length=1, max_length=512, pattern=r"\S"),
    after_sequence: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=100),
) -> ConversationMessagePage:
    transcript = cast(
        "TranscriptReads | None",
        getattr(request.app.state, "conversation_transcript", None),
    )
    startup = getattr(request.app.state, "graph_startup", None)
    headers = {"X-Sophia-Graph-Startup": startup.phase} if startup is not None else {}
    response.headers.update(headers)
    if transcript is None:
        raise HTTPException(503, "Conversation history unavailable", headers=headers)
    if life_id is not None and life_id != transcript.life_id:
        raise HTTPException(
            409, "Conversation cursor belongs to a different active life"
        )
    from sophia.cognition.experience_store import (
        AdmissionInProgress,
        ExperienceStoreError,
    )

    try:
        page = await transcript.poll(conversation_id, after_sequence, limit)
    except AdmissionInProgress:
        page = None
    except (ExperienceStoreError, DriverError, Neo4jError) as error:
        logger.warning("Conversation history read failed (%s)", type(error).__name__)
        raise HTTPException(
            503, "Conversation history unavailable", headers=headers
        ) from error
    except ValueError as error:
        raise HTTPException(422, "Invalid conversation cursor") from error
    if page is None:
        raise HTTPException(
            503,
            "Conversation history pending",
            headers={**headers, "Retry-After": "1"},
        )
    return page
