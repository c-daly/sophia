"""Authenticated, read-only cognitive inspection routes."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Literal, cast

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from logos_config import get_env_value
from logos_observability.cognition import (
    InspectionBrowsePage,
    InspectionPage,
    InspectionReadback,
    InspectionRecord,
    InspectionScopePage,
    InspectionVectorReadback,
    VectorKind,
)
from neo4j.exceptions import DriverError, Neo4jError

from sophia.api.auth import verify_token
from sophia.forecast_models import ForecastReport

if TYPE_CHECKING:
    from sophia.cognition.inspection import CognitiveInspector

logger = logging.getLogger(__name__)
router = APIRouter(
    prefix="/diagnostics/cognition",
    tags=["CognitiveInspection"],
    dependencies=[Depends(verify_token)],
)


def _inspector(request: Request) -> CognitiveInspector:
    inspector = getattr(request.app.state, "cognitive_inspector", None)
    if inspector is None:
        raise HTTPException(503, "Cognitive inspection unavailable")
    return cast("CognitiveInspector", inspector)


def _life(life_id: str | None) -> str:
    return (
        life_id or get_env_value("SOPHIA_MEMORY_LIFE_ID", default="sophia") or "sophia"
    )


def _storage_error(error: Exception) -> HTTPException:
    logger.warning("Cognitive inspection read failed (%s)", type(error).__name__)
    return HTTPException(503, "Cognitive evidence unavailable or failed validation")


@router.get(
    "/forecasts",
    response_model=ForecastReport,
    response_model_exclude_none=True,
    operation_id="getCognitiveForecasts",
)
def forecasts(
    request: Request,
    life_id: str | None = Query(None, min_length=1),
    start_sequence: int = Query(1, ge=1),
    end_sequence: int | None = Query(None, ge=1),
) -> ForecastReport:
    """Run a report on demand. Retain earlier context for the selected interval."""
    from sophia.cognition.experience_store import ExperienceStoreError
    from sophia.cognition.reliability_report import ReportRangeError, UnknownLife

    inspector = _inspector(request)
    try:
        return inspector.forecasts(_life(life_id), start_sequence, end_sequence)
    except UnknownLife as error:
        raise HTTPException(404, "Unknown memory life") from error
    except ReportRangeError as error:
        raise HTTPException(
            422, "Choose an ordered range with at most 5000 reviews"
        ) from error
    except (ValueError, DriverError, Neo4jError, ExperienceStoreError) as error:
        raise _storage_error(error) from error


@router.get(
    "/scopes", response_model=InspectionScopePage, operation_id="listCognitiveScopes"
)
def scopes(
    request: Request,
    kind: Literal["life", "conversation", "request"] = "life",
    life_id: str | None = Query(None, min_length=1),
    conversation_id: str | None = Query(None, min_length=1),
    cursor: str | None = Query(None, min_length=1, max_length=4096),
    limit: int = Query(50, ge=1, le=200),
) -> InspectionScopePage:
    inspector = _inspector(request)
    from sophia.cognition.experience_store import ExperienceStoreError

    try:
        return inspector.scopes(
            kind,
            life_id if kind == "life" else _life(life_id),
            conversation_id,
            cursor,
            limit,
        )
    except ValueError as error:
        raise HTTPException(422, "Invalid scope or cursor") from error
    except (DriverError, Neo4jError, ExperienceStoreError) as error:
        raise _storage_error(error) from error


@router.get(
    "/browse", response_model=InspectionBrowsePage, operation_id="browseCognitiveScopes"
)
def browse(
    request: Request,
    kind: Literal["life", "conversation", "request"] = "life",
    life_id: str | None = Query(None, min_length=1),
    conversation_id: str | None = Query(None, min_length=1),
    request_id: str | None = Query(None, min_length=1),
    cursor: str | None = Query(None, min_length=1, max_length=4096),
    limit: int = Query(50, ge=1, le=200),
) -> InspectionBrowsePage:
    inspector = _inspector(request)
    from sophia.cognition.experience_store import ExperienceStoreError

    try:
        return inspector.browse(
            kind,
            life_id if kind == "life" else _life(life_id),
            conversation_id,
            request_id,
            cursor,
            limit,
        )
    except ValueError as error:
        raise HTTPException(422, "Invalid browse scope or cursor") from error
    except (DriverError, Neo4jError, ExperienceStoreError) as error:
        raise _storage_error(error) from error


@router.get(
    "/timeline", response_model=InspectionPage, operation_id="listCognitiveTimeline"
)
def timeline(
    request: Request,
    life_id: str | None = Query(None, min_length=1),
    conversation_id: str | None = Query(None, min_length=1),
    request_id: str | None = Query(None, min_length=1),
    after_sequence: int | None = Query(None, ge=0),
    cursor: str | None = Query(None, min_length=1, max_length=4096),
    limit: int = Query(50, ge=1, le=200),
) -> InspectionPage:
    inspector = _inspector(request)
    from sophia.cognition.experience_store import ExperienceStoreError

    try:
        return inspector.timeline(
            _life(life_id), conversation_id, request_id, cursor, after_sequence, limit
        )
    except ValueError as error:
        raise HTTPException(422, "Invalid timeline filter or cursor") from error
    except (DriverError, Neo4jError, ExperienceStoreError) as error:
        raise _storage_error(error) from error


@router.get(
    "/interactions",
    response_model=InspectionPage,
    operation_id="listCognitiveInteractions",
)
def interactions(
    request: Request,
    life_id: str | None = Query(None, min_length=1),
    conversation_id: str | None = Query(None, min_length=1),
    request_id: str | None = Query(None, min_length=1),
    cursor: str | None = Query(None, min_length=1, max_length=4096),
    limit: int = Query(50, ge=1, le=50),
) -> InspectionPage:
    inspector = _inspector(request)
    from sophia.cognition.experience_store import ExperienceStoreError

    try:
        return inspector.interactions(
            _life(life_id), conversation_id, request_id, cursor, limit
        )
    except ValueError as error:
        raise HTTPException(422, "Invalid interaction filter or cursor") from error
    except (DriverError, Neo4jError, ExperienceStoreError) as error:
        raise _storage_error(error) from error


@router.get(
    "/events/{record_id}",
    response_model=InspectionRecord,
    operation_id="getCognitiveEvent",
)
def event(
    request: Request, record_id: str, life_id: str | None = Query(None, min_length=1)
) -> InspectionRecord:
    inspector = _inspector(request)
    from sophia.cognition.experience_store import ExperienceStoreError

    try:
        record = inspector.event(_life(life_id), record_id)
    except ValueError as error:
        raise HTTPException(422, "Invalid inspection record") from error
    except (DriverError, Neo4jError, ExperienceStoreError) as error:
        raise _storage_error(error) from error
    if record is None:
        raise HTTPException(404, "Cognitive event not found")
    return record


@router.get(
    "/events/{record_id}/readback",
    response_model=InspectionReadback,
    operation_id="readCognitiveEventMaterial",
)
def readback(
    request: Request, record_id: str, life_id: str | None = Query(None, min_length=1)
) -> InspectionReadback:
    inspector = _inspector(request)
    from sophia.cognition.experience_store import ExperienceStoreError

    try:
        result = inspector.readback(_life(life_id), record_id)
    except (DriverError, Neo4jError, ExperienceStoreError, ValueError) as error:
        raise _storage_error(error) from error
    if result is None:
        raise HTTPException(404, "Cognitive event not found")
    return result


@router.get(
    "/events/{record_id}/vectors",
    response_model=InspectionVectorReadback,
    operation_id="readCognitiveEventVector",
)
def read_vector(
    request: Request,
    record_id: str,
    life_id: str | None = Query(None, min_length=1),
    kind: VectorKind = "outer_whole",
    index: int = Query(0, ge=0),
) -> InspectionVectorReadback:
    inspector = _inspector(request)
    from sophia.cognition.experience_store import ExperienceStoreError
    from sophia.cognition.inspection import VectorSelectionError

    try:
        result = inspector.read_vector(_life(life_id), record_id, kind, index)
    except VectorSelectionError as error:
        raise HTTPException(422, "Invalid vector selection") from error
    except (DriverError, Neo4jError, ExperienceStoreError, ValueError) as error:
        raise _storage_error(error) from error
    if result is None:
        raise HTTPException(404, "Cognitive event not found")
    return result
