"""Observe membership writes within one maintenance job, including partial jobs."""

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import wraps
import logging
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MembershipChange:
    child: str
    previous: str | None
    parent: str
    edge: str
    occurred_at: datetime
    trigger: tuple[str, str, str, str] | None


# One worker can run a whole emergence tree. Concurrent jobs and ordinary
# ingestion must never add to each other's set of changes.
_pending: ContextVar[list[MembershipChange] | None] = ContextVar(
    "membership_changes", default=None
)
Review = Callable[[list[MembershipChange]], None]


def record_membership(
    child: str,
    previous: str | None,
    parent: str,
    edge: str,
    trigger: tuple[str, str, str, str] | None = None,
) -> None:
    pending = _pending.get()
    if pending is not None and isinstance(edge, str) and edge:
        pending.append(
            MembershipChange(child, previous, parent, edge, datetime.now(UTC), trigger)
        )


def after_changes(handler: Callable[..., None], review: Review) -> Callable[..., None]:
    """Give an optional reviewer the writes once the graph handler is done."""

    @wraps(handler)
    def run(*args: Any, **kwargs: Any) -> None:
        changes: list[MembershipChange] = []
        token = _pending.set(changes)
        try:
            handler(*args, **kwargs)
        finally:
            _pending.reset(token)
            if changes:
                try:
                    review(changes)
                except Exception:
                    # Replaying structural edits cannot retry an AM read or write.
                    logger.exception(
                        "Review of %d membership edits failed", len(changes)
                    )

    return run
