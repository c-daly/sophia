"""Independent ordinary memory owners for Sophia's configured embodiments."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import logging
from threading import Lock
from typing import Any, Literal

from pydantic import JsonValue
import torch

from sophia.cognition.body_identity import body_life_id
from sophia.cognition.body_observations import (
    BodyObservationSession,
    ObservationSource,
    observation_cue,
)
from sophia.cognition.experience import (
    DecodedExperience,
    ExperienceKind,
    canonical_json,
)
from sophia.cognition.experience_service import ExperienceCoordinator, ExperienceService
from sophia.cognition.experience_store import OwnershipError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BodyRecall:
    body_id: str
    status: Literal["supported", "no_match", "ambiguous", "unavailable", "failed"]
    evidence: tuple[DecodedExperience, ...] = ()
    error: str | None = None


def _names(names: Sequence[str]) -> tuple[str, ...]:
    if isinstance(names, str):
        raise ValueError("expected a sequence of body names")
    for name in names:
        body_life_id(name)
    if len(names) != len(set(names)):
        raise ValueError("duplicate body_id")
    return tuple(names)


def _read(
    name: str,
    memory: ExperienceCoordinator,
    cue: torch.Tensor,
    sensor: str | None,
    value: JsonValue,
) -> BodyRecall:
    """Check provenance after retrieval. Retain all ties without ranking sources."""
    evidence = []
    alternatives = set()
    for item in memory.recall(cue):
        event = item.experience
        if event.role != "body_observation":
            continue
        content = event.content
        if (
            event.life_id != body_life_id(name)
            or event.source != "body"
            or event.kind != ExperienceKind.OBSERVATION
            or not isinstance(content, dict)
            or content.get("body_id") != name
        ):
            raise ValueError("body recall provenance mismatch")
        if sensor is not None:
            samples = content.get("samples")
            sample = samples.get(sensor) if isinstance(samples, dict) else None
            if not isinstance(sample, dict) or sample.get("status") not in (
                "present",
                "quiet",
            ):
                continue
            reading = sample.get("value")
            if value is not None and canonical_json(reading) != canonical_json(value):
                continue
            # A request for one sensor can be underspecified in time or frame.
            # Distinct readings are alternatives, even if one occurs more often.
            alternatives.add(
                canonical_json({k: v for k, v in sample.items() if k != "capture_time"})
            )
        evidence.append(item)
    if not evidence:
        return BodyRecall(name, "no_match")
    return BodyRecall(
        name, "ambiguous" if len(alternatives) > 1 else "supported", tuple(evidence)
    )


class BodyMemories:
    """Manage memory lifetimes independently from the shorter body connections."""

    def __init__(self) -> None:
        self._owners: dict[str, ExperienceService | None] = {}
        self._reads: dict[str, asyncio.Task[BodyRecall]] = {}
        self._closing: dict[str, asyncio.Task[None]] = {}
        self._connected: set[str] = set()
        self._lock = Lock()

    @classmethod
    async def start(
        cls,
        driver: Any,
        database: str,
        body_ids: Sequence[str],
        *,
        checkpoint_interval: int = 64,
    ) -> BodyMemories:
        """Restore only configured names. Keep failed owners explicitly unavailable."""
        memories = cls()
        try:
            for name in _names(body_ids):
                try:
                    owner = await ExperienceService.start(
                        driver,
                        database,
                        body_life_id(name),
                        checkpoint_interval=checkpoint_interval,
                    )
                except Exception as exc:
                    logger.warning(
                        "Body memory could not open (%s)", type(exc).__name__
                    )
                    memories._owners[name] = None
                else:
                    memories._owners[name] = owner
        except BaseException:
            await memories.close()
            raise
        return memories

    def coordinator(self, body_id: str) -> ExperienceCoordinator:
        """Use the same owner for passive observations and any action effects."""
        owner = self._owners.get(body_id)
        if owner is None:
            raise LookupError("body memory unavailable")
        return owner.coordinator

    @contextmanager
    def session(
        self,
        body_id: str,
        body: ObservationSource,
        *,
        max_age: Mapping[str, float] | None = None,
        read_payload: Callable[[str], bytes] | None = None,
    ) -> Iterator[BodyObservationSession]:
        """Borrow an operator-owned connection for exactly one active intake."""
        session = BodyObservationSession(
            self.coordinator(body_id), body, max_age=max_age, read_payload=read_payload
        )
        with self._lock:
            if body_id in self._connected:
                raise ValueError("body already connected")
            self._connected.add(body_id)
        try:
            yield session
        finally:
            session.close()
            with self._lock:
                self._connected.remove(body_id)

    async def recall(
        self,
        body_ids: Sequence[str] | None = None,
        *,
        sensor: str | None = None,
        value: JsonValue = None,
        timeout: float | None = None,
    ) -> dict[str, BodyRecall]:
        """Search selected lives concurrently, preserving each result and failure."""
        names = tuple(self._owners) if body_ids is None else _names(body_ids)
        cue = observation_cue(sensor, value=value)

        async def search(name: str) -> BodyRecall:
            def finished(task: asyncio.Task[BodyRecall]) -> None:
                del self._reads[name]
                if not task.cancelled():
                    # A timed-out caller can no longer observe a late failure.
                    task.exception()

            try:
                async with asyncio.timeout(timeout):
                    # A timeout cannot stop a thread. Wait for the previous read
                    # within this caller's budget, without reusing its answer.
                    while name in self._reads and self._owners.get(name) is not None:
                        await asyncio.wait([self._reads[name]])
                    owner = self._owners.get(name)
                    if owner is None:
                        return BodyRecall(name, "unavailable")
                    task = asyncio.create_task(
                        asyncio.to_thread(
                            _read, name, owner.coordinator, cue, sensor, value
                        )
                    )
                    self._reads[name] = task
                    task.add_done_callback(finished)
                    return await asyncio.shield(task)
            except (OwnershipError, ConnectionError, TimeoutError) as exc:
                return BodyRecall(name, "unavailable", error=type(exc).__name__)
            except Exception as exc:
                return BodyRecall(name, "failed", error=type(exc).__name__)

        results = await asyncio.gather(*(search(name) for name in names))
        return {result.body_id: result for result in results}

    async def _drain(self, body_id: str, owner: ExperienceService) -> None:
        if body_id in self._reads:
            await asyncio.wait([self._reads[body_id]])
        await owner.close()

    async def close_body(self, body_id: str) -> None:
        """Stop admitting reads before draining the worker and releasing its lease."""
        owner = self._owners[body_id]
        if owner is not None:
            self._owners[body_id] = None
            self._closing[body_id] = asyncio.create_task(self._drain(body_id, owner))
        if closing := self._closing.get(body_id):
            try:
                await asyncio.shield(closing)
            except asyncio.CancelledError:
                try:
                    await asyncio.shield(closing)
                finally:
                    raise

    async def close(self) -> None:
        """Attempt release of every lease, including after a shutdown error."""
        outcomes = await asyncio.gather(
            *(self.close_body(name) for name in self._owners), return_exceptions=True
        )
        for outcome in outcomes:
            if isinstance(outcome, BaseException):
                raise outcome
