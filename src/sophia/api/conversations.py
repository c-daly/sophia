"""Authenticated, read-only conversation replay from Sophia's active life."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, cast

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from logos_events.language import ConversationMessagePage
from neo4j.exceptions import DriverError, Neo4jError

from sophia.api.auth import verify_token

if TYPE_CHECKING:
    from sophia.cognition.conversation_transcript import ConversationTranscript

logger = logging.getLogger(__name__)
router = APIRouter(
    prefix="/conversations", tags=["Conversation"], dependencies=[Depends(verify_token)]
)


@router.get(
    "/messages",
    response_model=ConversationMessagePage,
    operation_id="listConversationMessages",
)
def messages(
    request: Request,
    conversation_id: str = Query(..., min_length=1, max_length=512, pattern=r"\S"),
    life_id: str | None = Query(None, min_length=1, max_length=512, pattern=r"\S"),
    after_sequence: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=100),
) -> ConversationMessagePage:
    transcript = cast(
        "ConversationTranscript | None",
        getattr(request.app.state, "conversation_transcript", None),
    )
    if transcript is None:
        raise HTTPException(503, "Conversation history unavailable")
    if life_id is not None and life_id != transcript.life_id:
        raise HTTPException(
            409, "Conversation cursor belongs to a different active life"
        )
    from sophia.cognition.experience_store import ExperienceStoreError

    try:
        return transcript.page(
            conversation_id, after_sequence=after_sequence, limit=limit
        )
    except (ExperienceStoreError, DriverError, Neo4jError) as error:
        logger.warning("Conversation history read failed (%s)", type(error).__name__)
        raise HTTPException(503, "Conversation history unavailable") from error
    except ValueError as error:
        raise HTTPException(422, "Invalid conversation cursor") from error
