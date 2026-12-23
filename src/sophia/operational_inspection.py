"""Bounded, process-local operational observations for cognitive inspection.

These records supplement the durable experience history. They never establish
receipt durability, alter a delivery decision, or write to an external store.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime
from threading import Lock
from uuid import uuid4

from logos_observability.cognition import (
    Availability,
    CognitiveCorrelation,
    EvidenceReference,
    InspectionDetail,
    InspectionRecord,
)


@dataclass(frozen=True)
class OperationalInspectionSnapshot:
    records: tuple[InspectionRecord, ...]
    dropped_count: int


class OperationalInspectionRecorder:
    """Keep recent observations in emission order for one life and process."""

    def __init__(self, life_id: str, *, capacity: int = 512) -> None:
        if not life_id or capacity < 1:
            raise ValueError("inspection requires a life and positive capacity")
        self._life_id = life_id
        self._records: deque[InspectionRecord] = deque(maxlen=capacity)
        self._capacity = capacity
        self._dropped_count = 0
        self._lock = Lock()

    @property
    def life_id(self) -> str:
        return self._life_id

    def note_drop(self) -> None:
        """Account for an observation that could not be safely constructed."""
        with self._lock:
            self._dropped_count += 1

    def record(
        self,
        detail: InspectionDetail,
        outcome: str,
        correlation: CognitiveCorrelation | None = None,
        *,
        reason: str | None = None,
        references: tuple[EvidenceReference, ...] = (),
        availability: Availability = "available",
    ) -> None:
        """Append a fail-soft observation without I/O or model/state changes."""
        try:
            correlation = correlation or CognitiveCorrelation()
            if correlation.life_id not in (None, self._life_id):
                raise ValueError("inspection life differs from recorder life")
            correlation = correlation.model_copy(
                update={"life_id": self._life_id, "observed_at": datetime.now(UTC)}
            )
            prefix = (
                "delivery-stage"
                if detail.kind in ("delivery", "context")
                else "operation-stage"
            )
            record = InspectionRecord(
                record_id=f"{prefix}:{uuid4()}",
                producer="sophia",
                correlation=correlation,
                availability=availability,
                outcome=outcome,
                reason=reason,
                references=references,
                detail=detail,
            )
            if len(record.model_dump_json().encode("utf-8")) > 16 * 1024:
                self.note_drop()
                return
            with self._lock:
                if len(self._records) == self._capacity:
                    self._dropped_count += 1
                self._records.append(record)
        except Exception:
            self.note_drop()

    def snapshot(self) -> OperationalInspectionSnapshot:
        with self._lock:
            return OperationalInspectionSnapshot(
                records=tuple(self._records), dropped_count=self._dropped_count
            )

    def records_for_event(self, event_id: str) -> tuple[InspectionRecord, ...]:
        return tuple(
            record
            for record in self.snapshot().records
            if record.correlation.event_id == event_id
        )

    def get(self, record_id: str) -> InspectionRecord | None:
        return next(
            (
                record
                for record in self.snapshot().records
                if record.record_id == record_id
            ),
            None,
        )
