"""Read-only projection of the life journal and actual cognitive decisions."""

from __future__ import annotations

import base64
import binascii
import json
from collections.abc import Callable
from typing import Any, Literal, TypeVar
import torch

from logos_observability.cognition import (
    AssociationCandidate,
    AssociationDetail,
    BindingDetail,
    BodyDetail,
    CognitiveCorrelation,
    ContextDetail,
    EvidenceReference,
    GraphDetail,
    InspectionBrowsePage,
    InspectionBrowseScope,
    InspectionDetail,
    InspectionPage,
    InspectionReadback,
    InspectionRecord,
    InspectionScope,
    InspectionScopePage,
    InspectionScopeSummary,
    InspectionVector,
    InspectionVectorReadback,
    ReceiptDetail,
    VectorKind,
)
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from sophia.cognition.associative_enrichment import AssociationResult
from sophia.cognition.continuing_memory import journal_metadata
from sophia.cognition.experience import AdmissionReceipt, Experience
from sophia.cognition.experience_service import ExperienceCoordinator
from sophia.forecast_models import ForecastReport, ForecastReview
from sophia.cognition.tensors import content_digest
from sophia.cognition.experience_store import (
    CorruptExperienceStore,
    JournalReadRecord,
    Neo4jExperienceStore,
    OwnershipError,
)
from sophia.operational_inspection import OperationalInspectionRecorder
from sophia.ingestion.association_delivery import _event_id
from sophia.ingestion.association_store import (
    AssociationDeliveryPlan,
    StoredAssociationPlan,
)

_InteractionItem = TypeVar("_InteractionItem")
_INTERACTION_LIST_LIMIT = 100
_INTERACTION_TEXT_LIMIT = 2048
_INTERACTION_RECORD_BYTES = 128 * 1024
_GROUP_LIMIT = 32


class VectorSelectionError(ValueError):
    """The requested vector kind or member index is outside the occurrence."""


class _TimelineCursor(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    kind: Literal["timeline"] = "timeline"
    life_id: str
    conversation_id: str | None
    request_id: str | None
    after_sequence: int = Field(ge=0)
    high_watermark: int = Field(ge=0)
    operations_end: str | None = None
    operations_after: str | None = None


class _InteractionCursor(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    kind: Literal["interactions"] = "interactions"
    life_id: str
    conversation_id: str | None
    request_id: str | None
    after_sequence: int = Field(ge=0)
    high_watermark: int = Field(ge=0)


class _ScopeCursor(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    kind: Literal["life", "conversation", "request"]
    life_id: str | None
    conversation_id: str | None
    after_id: str


class _BrowseCursor(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    kind: Literal["browse"] = "browse"
    scope_kind: Literal["life", "conversation", "request"]
    life_id: str | None
    conversation_id: str | None
    request_id: str | None
    after_id: str = Field(min_length=1)
    after_sequence: int | None = Field(default=None, ge=1)
    high_watermark: int | None = Field(default=None, ge=0)
    completed_watermark: int | None = Field(default=None, ge=0)


class _GraphStepID(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    event_id: str
    step: str


class _AssociationGroupID(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    event_id: str = Field(min_length=1)
    index: int = Field(ge=0, lt=_GROUP_LIMIT)


def _encode_cursor(cursor: BaseModel) -> str:
    return base64.urlsafe_b64encode(cursor.model_dump_json().encode()).decode()


def _cursor_payload(cursor: str) -> bytes:
    try:
        if len(cursor) > 4096:
            raise ValueError("inspection cursor is too long")
        return base64.b64decode(cursor.encode("ascii"), altchars=b"-_", validate=True)
    except (UnicodeError, binascii.Error) as error:
        raise ValueError("invalid inspection cursor") from error


def _experience(life_id: str, entry: JournalReadRecord) -> Experience | None:
    if entry.payload is None:
        return None
    try:
        experience = Experience.from_wire_text(json.loads(entry.payload)["experience"])
    except (KeyError, TypeError, ValueError) as error:
        raise CorruptExperienceStore("invalid journal experience") from error
    if (experience.life_id, experience.event_id) != (life_id, entry.event_id):
        raise CorruptExperienceStore(
            "journal experience identity disagrees with record"
        )
    return experience


def _receipt(life_id: str, entry: JournalReadRecord) -> AdmissionReceipt | None:
    if entry.receipt is None:
        return None
    try:
        receipt = AdmissionReceipt.model_validate_json(entry.receipt)
    except ValidationError as error:
        raise CorruptExperienceStore("invalid journal receipt") from error
    if (receipt.life_id, receipt.event_id, receipt.sequence) != (
        life_id,
        entry.event_id,
        entry.sequence,
    ):
        raise CorruptExperienceStore("journal receipt identity disagrees with record")
    return receipt


def committed_experience(life_id: str, entry: JournalReadRecord) -> Experience:
    """Read a completed journal payload without opening the live memory owner."""
    event = _experience(life_id, entry)
    receipt = _receipt(life_id, entry)
    if event is None or receipt is None:
        raise CorruptExperienceStore("expected a completed experience and receipt")
    if (
        receipt.source_digest is not None
        and receipt.source_digest != event.source_digest()
    ):
        raise CorruptExperienceStore("journal content disagrees with receipt")
    return event


def _receipt_detail(
    receipt: AdmissionReceipt | None, metadata: dict[str, object]
) -> ReceiptDetail:
    properties = {
        name: metadata.get(name) for name in ("experience_kind", "source", "role")
    }
    if receipt is not None:
        properties.update(
            receipt.model_dump(
                exclude={"life_id", "event_id", "sequence", "occurred_at", "provenance"}
            )
        )
    else:
        properties["status"] = "pending"
    return ReceiptDetail.model_validate(properties)


def _metadata(
    entry: JournalReadRecord, experience: Experience | None
) -> dict[str, object]:
    fields = (
        "conversation_id",
        "request_id",
        "experience_kind",
        "source",
        "role",
        "occurred_at",
        "produced_at",
        "related_event_ids",
    )
    indexed = {name: entry.properties.get(name) for name in fields}
    if experience is None:
        return indexed
    metadata = journal_metadata(experience).properties()
    derived = {name: metadata[name] for name in fields}
    if indexed["conversation_id"] is not None and indexed != derived:
        raise CorruptExperienceStore("journal inspection index disagrees with payload")
    for name in (
        "association_status",
        "graph_stored_node_count",
        "graph_stored_edge_count",
    ):
        if name in entry.properties and entry.properties[name] != metadata[name]:
            raise CorruptExperienceStore("journal summary index disagrees with payload")
    return derived


def _details(
    experience: Experience, *, include_prepared_input: bool = True
) -> tuple[InspectionDetail, str] | None:
    """Project recorded domain observations without recomputing cognitive work."""
    content = experience.content
    if not isinstance(content, dict):
        return None
    if experience.role in {"graph_annotation", "graph_processing"}:
        result = content.get("result")
        graph = result if isinstance(result, dict) else {}
        detail = GraphDetail.model_validate(
            {
                "operation": experience.role,
                "node_ids": graph.get("stored_node_ids", []),
                "edge_ids": graph.get("stored_edge_ids", []),
                "resolved_mentions": graph.get("resolved_mentions", []),
            }
        )
        return detail, str(content.get("status", "recorded"))
    if experience.role == "graph_bound_annotation":
        complete = content.get("bindings_complete")
        status = "complete" if complete is True else "incomplete"
        return (
            BindingDetail.model_validate(
                {
                    "status": status,
                    "bindings": content.get("bindings", []),
                    "bindings_complete": complete,
                }
            ),
            status,
        )
    if experience.role == "association_query":
        # Older full-result formats remain accessible through retained readback.
        if "contribution" not in content or "supporting_count" not in content:
            return None
        evidence = content.get("evidence")
        if not isinstance(evidence, list):
            raise ValueError("invalid recorded association evidence")
        status = str(content["status"])
        return (
            AssociationDetail.model_validate(
                {
                    # Each selected source is projected as its own linked detail.
                    **{key: value for key, value in content.items() if key != "groups"},
                    "evidence": evidence[:100],
                    "eligible_count": len(evidence),
                    "evidence_truncated": len(evidence) > 100,
                }
            ),
            status,
        )
    if experience.kind.value == "context":
        payload = content.get("payload")
        if isinstance(payload, dict) and "provider_request_prepared" in payload:
            prepared = payload["provider_request_prepared"] is True
            status = "prepared" if prepared else "unavailable"
            return (
                ContextDetail.model_validate(
                    {
                        "disposition": status,
                        "generation": payload.get("context_generation"),
                        "status": payload.get("context_status"),
                        "provider_request_id": experience.request_id,
                        "prepared_input": (
                            payload if prepared and include_prepared_input else None
                        ),
                    }
                ),
                status,
            )
    if experience.role in {"body_action_intent", "body_action_result"}:
        status = str(content.get("status", "intent"))
        return (
            BodyDetail.model_validate(
                {
                    "operation": experience.role,
                    "status": status,
                    "measured_effect": content.get("effect"),
                }
            ),
            status,
        )
    return None


def _record(
    life_id: str,
    entry: JournalReadRecord,
    *,
    include_detail: bool = False,
    include_prepared_input: bool = True,
) -> tuple[InspectionRecord, AdmissionReceipt | None]:
    experience = _experience(life_id, entry)
    metadata = _metadata(entry, experience)
    receipt = _receipt(life_id, entry)
    receipt_detail = _receipt_detail(receipt, metadata)
    correlation = CognitiveCorrelation.model_validate(
        {
            "life_id": life_id,
            "event_id": entry.event_id,
            "sequence": entry.sequence,
            "conversation_id": metadata["conversation_id"],
            "request_id": metadata["request_id"],
            "occurred_at": metadata["occurred_at"],
            "produced_at": metadata["produced_at"],
            "related_event_ids": metadata["related_event_ids"] or (),
        }
    )
    references = [
        EvidenceReference(
            kind="experience", id=event_id, life_id=life_id, relation="related"
        )
        for event_id in correlation.related_event_ids
    ]
    if receipt is not None:
        references.append(
            EvidenceReference(
                kind="retained_whole",
                id=entry.event_id,
                life_id=life_id,
                digest=receipt.whole_digest,
            )
        )
    detail: InspectionDetail = receipt_detail
    outcome = receipt_detail.status
    reason = None
    availability: Literal["available", "partial"] = "available"
    if receipt is None:
        availability, reason = "partial", "journal admission has no completed receipt"
    elif include_detail and experience is not None:
        try:
            observed = _details(
                experience, include_prepared_input=include_prepared_input
            )
        except (ValidationError, ValueError, KeyError):
            observed = None
            availability, reason = (
                "partial",
                "recorded stage detail cannot be projected",
            )
        if observed is not None:
            detail, outcome = observed
    return (
        InspectionRecord(
            record_id=entry.event_id,
            producer="sophia",
            correlation=correlation,
            availability=availability,
            outcome=outcome,
            reason=reason,
            references=tuple(references),
            detail=detail,
        ),
        receipt,
    )


class CognitiveInspector:
    """Borrow a read-only view of the durable store and optional active owner."""

    def __init__(
        self,
        store: Neo4jExperienceStore,
        coordinator: ExperienceCoordinator | None,
        association_reader: (
            Callable[[str, str], StoredAssociationPlan | None] | None
        ) = None,
        graph_steps: Callable[[str, str], tuple[tuple[str, ...], bool]] | None = None,
        graph_step: Callable[[str, str, str], dict[str, Any] | None] | None = None,
        operations: OperationalInspectionRecorder | None = None,
    ) -> None:
        self._store = store
        self._coordinator = coordinator
        self._association_reader = association_reader
        self._graph_steps = graph_steps
        self._graph_step = graph_step
        self._operations = operations

    def forecasts(
        self, life_id: str, start_sequence: int, end_sequence: int | None
    ) -> ForecastReport:
        from sophia.cognition.reliability_report import report

        reviews: list[ForecastReview] = []
        result = report(
            self._store,
            life_id,
            start_sequence=start_sequence,
            end_sequence=end_sequence,
            reviews=reviews,
        )
        return ForecastReport.model_validate(
            {
                "life_id": life_id,
                "high_watermark": result["high_watermark"],
                "pending_rows": result["pending_rows"],
                "reviews": reviews,
            }
        )

    def timeline(
        self,
        life_id: str,
        conversation_id: str | None,
        request_id: str | None,
        cursor: str | None,
        after_sequence: int | None,
        limit: int,
    ) -> InspectionPage:
        after = after_sequence or 0
        upper = None
        if cursor is not None:
            if after_sequence is not None:
                raise ValueError("cursor and after_sequence are mutually exclusive")
            position = _TimelineCursor.model_validate_json(_cursor_payload(cursor))
            if (position.life_id, position.conversation_id, position.request_id) != (
                life_id,
                conversation_id,
                request_id,
            ):
                raise ValueError("cursor belongs to a different investigation scope")
            if position.operations_end is not None:
                return self._append_operations(position, [], limit)
            after, upper = position.after_sequence, position.high_watermark
        page = self._store.inspect_page(
            life_id,
            conversation_id=conversation_id,
            request_id=request_id,
            after_sequence=after,
            high_watermark=upper,
            limit=limit,
        )
        if page is None:
            return InspectionPage(availability="unavailable", reason="life not found")
        records = []
        for entry in page.records:
            record, _ = _record(life_id, entry)
            if (
                conversation_id is not None
                and record.correlation.conversation_id != conversation_id
            ):
                continue
            if request_id is not None and record.correlation.request_id != request_id:
                continue
            records.append(record)
        next_cursor = (
            _encode_cursor(
                _TimelineCursor(
                    life_id=life_id,
                    conversation_id=conversation_id,
                    request_id=request_id,
                    after_sequence=page.next_sequence,
                    high_watermark=page.high_watermark,
                )
            )
            if page.next_sequence is not None
            else None
        )
        if next_cursor is None and self._operations is not None:
            return self._append_operations(
                _TimelineCursor(
                    life_id=life_id,
                    conversation_id=conversation_id,
                    request_id=request_id,
                    after_sequence=page.high_watermark,
                    high_watermark=page.high_watermark,
                ),
                records,
                limit,
            )
        return InspectionPage(
            records=tuple(records),
            next_cursor=next_cursor,
            high_watermark=page.high_watermark,
        )

    def _append_operations(
        self, position: _TimelineCursor, records: list[InspectionRecord], limit: int
    ) -> InspectionPage:
        """Page a bounded operational snapshot after the durable admission stream."""
        recorder = self._operations
        if recorder is None or recorder.life_id != position.life_id:
            return InspectionPage(
                records=tuple(records), high_watermark=position.high_watermark
            )
        snapshot = recorder.snapshot()
        reason = (
            "Operational observations are process-local and may expire. "
            f"{snapshot.dropped_count} observations dropped or evicted since startup."
        )
        candidates = [
            record
            for record in snapshot.records
            if (
                record.correlation.sequence is None
                or record.correlation.sequence <= position.high_watermark
            )
            and (
                position.conversation_id is None
                or record.correlation.conversation_id == position.conversation_id
            )
            and (
                position.request_id is None
                or record.correlation.request_id == position.request_id
            )
        ]
        ids = [record.record_id for record in candidates]
        if position.operations_end is not None:
            if position.operations_end not in ids:
                candidates = []
                reason += " The requested operational snapshot has expired."
            else:
                candidates = candidates[: ids.index(position.operations_end) + 1]
                if position.operations_after is not None:
                    if position.operations_after in ids:
                        candidates = candidates[
                            ids.index(position.operations_after) + 1 :
                        ]
                    else:
                        reason += " Earlier observations in the snapshot have expired."
        end = candidates[-1].record_id if candidates else None
        room = limit - len(records)
        selected = candidates[:room]
        next_cursor = None
        if len(candidates) > room:
            next_cursor = _encode_cursor(
                position.model_copy(
                    update={
                        "operations_end": end,
                        "operations_after": (
                            selected[-1].record_id
                            if selected
                            else position.operations_after
                        ),
                    }
                )
            )
        return InspectionPage(
            records=(*records, *selected),
            next_cursor=next_cursor,
            high_watermark=position.high_watermark,
            availability="partial",
            reason=reason,
        )

    def scopes(
        self,
        kind: Literal["life", "conversation", "request"],
        life_id: str | None,
        conversation_id: str | None,
        cursor: str | None,
        limit: int,
    ) -> InspectionScopePage:
        after_id = None
        if cursor is not None:
            position = _ScopeCursor.model_validate_json(_cursor_payload(cursor))
            if (position.kind, position.life_id, position.conversation_id) != (
                kind,
                life_id,
                conversation_id,
            ):
                raise ValueError("cursor belongs to a different investigation scope")
            after_id = position.after_id
        page = self._store.inspect_scopes(
            kind,
            life_id=life_id,
            conversation_id=conversation_id,
            after_id=after_id,
            limit=limit,
        )
        scopes = tuple(
            InspectionScope(
                kind=kind,
                id=identity,
                life_id=identity if kind == "life" else life_id,
                conversation_id=identity if kind == "conversation" else conversation_id,
                high_watermark=watermark,
            )
            for identity, watermark in page.scopes
        )
        next_cursor = (
            _encode_cursor(
                _ScopeCursor(
                    kind=kind,
                    life_id=life_id,
                    conversation_id=conversation_id,
                    after_id=page.next_id,
                )
            )
            if page.next_id is not None
            else None
        )
        return InspectionScopePage(
            scopes=scopes,
            next_cursor=next_cursor,
            availability="partial" if page.has_unindexed_records else "available",
            reason=(
                "some earlier records lack scope index; query a known ID directly"
                if page.has_unindexed_records
                else None
            ),
        )

    def browse(
        self,
        kind: Literal["life", "conversation", "request"],
        life_id: str | None,
        conversation_id: str | None,
        request_id: str | None,
        cursor: str | None,
        limit: int,
    ) -> InspectionBrowsePage:
        position = None
        if cursor is not None:
            position = _BrowseCursor.model_validate_json(_cursor_payload(cursor))
            if (
                position.scope_kind,
                position.life_id,
                position.conversation_id,
                position.request_id,
            ) != (kind, life_id, conversation_id, request_id):
                raise ValueError("cursor belongs to a different browse scope")
        page = self._store.inspect_browse(
            kind,
            life_id=life_id,
            conversation_id=conversation_id,
            request_id=request_id,
            after_id=position.after_id if position else None,
            after_sequence=position.after_sequence if position else None,
            high_watermark=position.high_watermark if position else None,
            completed_watermark=position.completed_watermark if position else None,
            limit=limit,
        )
        if page is None:
            return InspectionBrowsePage(
                availability="unavailable", reason="life not found"
            )
        items = tuple(
            InspectionBrowseScope(
                kind=kind,
                id=item.identity,
                life_id=item.life_id,
                conversation_id=item.conversation_id,
                summary=InspectionScopeSummary.model_validate(item.summary),
            )
            for item in page.items
        )
        reasons = []
        if page.has_unindexed_records:
            reasons.append(
                "Some retained journal records lack complete scope metadata."
            )
        if any(item.summary.counts_truncated for item in items):
            reasons.append(
                "Some metadata category counts are outside the returned limit."
            )
        next_cursor = (
            _encode_cursor(
                _BrowseCursor(
                    scope_kind=kind,
                    life_id=life_id,
                    conversation_id=conversation_id,
                    request_id=request_id,
                    after_id=page.next_id,
                    after_sequence=page.next_sequence,
                    high_watermark=page.high_watermark,
                    completed_watermark=page.completed_watermark,
                )
            )
            if page.next_id is not None
            else None
        )
        return InspectionBrowsePage(
            items=items,
            high_watermark=page.high_watermark,
            next_cursor=next_cursor,
            availability="partial" if reasons else "available",
            reason=" ".join(reasons) or None,
        )

    def event(self, life_id: str, event_id: str) -> InspectionRecord | None:
        entry = self._store.inspect_entry(life_id, event_id)
        if entry is None:
            if event_id.startswith(("delivery-stage:", "operation-stage:")):
                if self._operations is not None and self._operations.life_id == life_id:
                    return self._operations.get(event_id)
            elif event_id.startswith("graph-step:"):
                return self._read_graph_step(life_id, event_id)
            elif event_id.startswith("association-group:"):
                return self._read_association_group(life_id, event_id)
            return None
        record, _ = _record(life_id, entry, include_detail=True)
        if self._operations is not None and self._operations.life_id == life_id:
            observed = self._operations.records_for_event(event_id)
            references = tuple(
                EvidenceReference(
                    kind="inspection_record",
                    id=stage.record_id,
                    life_id=life_id,
                    label=stage.outcome,
                    relation="observed_delivery",
                )
                for stage in observed[-64:]
            )
            record = record.model_copy(
                update={"references": (*record.references, *references)}
            )
        if isinstance(record.detail, AssociationDetail):
            return self._association_inspection(life_id, entry, record)
        if isinstance(record.detail, GraphDetail):
            return self._graph_references(life_id, entry, record)
        if isinstance(record.detail, ContextDetail):
            return self._context_references(life_id, entry, record)
        return record

    @staticmethod
    def _proposal_id(life_id: str, entry: JournalReadRecord) -> str | None:
        experience = _experience(life_id, entry)
        if experience is None or experience.role != "graph_annotation":
            return None
        content = experience.content
        if not isinstance(content, dict):
            return None
        value = content.get("proposal_id")
        return value if isinstance(value, str) else None

    def _graph_references(
        self, life_id: str, entry: JournalReadRecord, record: InspectionRecord
    ) -> InspectionRecord:
        proposal_id = self._proposal_id(life_id, entry)
        if self._graph_steps is None or proposal_id is None:
            return record
        steps, truncated = self._graph_steps(life_id, proposal_id)
        references = tuple(
            EvidenceReference(
                kind="graph_step",
                id="graph-step:"
                + _encode_cursor(_GraphStepID(event_id=entry.event_id, step=step)),
                life_id=life_id,
                label=step,
                relation="processing_step",
            )
            for step in steps
        )
        return record.model_copy(
            update={
                "references": (*record.references, *references),
                "availability": "partial" if truncated else record.availability,
                "reason": (
                    "processing step references exceed the inspection limit"
                    if truncated
                    else record.reason
                ),
            }
        )

    def _read_graph_step(self, life_id: str, record_id: str) -> InspectionRecord | None:
        if self._graph_step is None:
            return None
        position = _GraphStepID.model_validate_json(
            _cursor_payload(record_id.removeprefix("graph-step:"))
        )
        entry = self._store.inspect_entry(life_id, position.event_id)
        if entry is None:
            return None
        proposal_id = self._proposal_id(life_id, entry)
        if proposal_id is None:
            return None
        step = self._graph_step(life_id, proposal_id, position.step)
        if step is None:
            return None
        original, _ = _record(life_id, entry)
        inspection = step.get("inspection") or {}
        selected = inspection.get("selected_uuid")
        nearest = inspection.get("nearest_uuid")
        selected_ref = (
            EvidenceReference(kind="graph_node", id=selected, life_id=life_id)
            if selected
            else None
        )
        references = [
            EvidenceReference(
                kind="experience",
                id=entry.event_id,
                life_id=life_id,
                relation="graph_annotation",
            )
        ]
        memory = step.get("memory", {}) if position.step == "recognition" else {}
        for relation, event_ids in (
            ("recalled_observation", memory.get("observations", ())),
            (
                "recalled_encounter",
                [e["event_id"] for e in memory.get("encounters", ())],
            ),
            ("recognition_support", inspection.get("supporting_event_ids", ())),
        ):
            references.extend(
                EvidenceReference(
                    kind="experience",
                    id=event_id,
                    life_id=life_id,
                    relation=relation,
                )
                for event_id in event_ids
            )
        if nearest and nearest != selected:
            references.append(
                EvidenceReference(
                    kind="graph_node",
                    id=nearest,
                    life_id=life_id,
                    relation="nearest_candidate",
                )
            )
        uuid = step.get("uuid")
        edge_uuid = None
        if position.step.startswith("edge:"):
            edge_uuid = uuid
        elif position.step.endswith(":park"):
            edge_uuid = step.get("edge_uuid")
        graph_nodes = tuple(
            value["node_uuid"] for value in step.get("relevant_context", [])
        )
        if uuid and not position.step.startswith("edge:"):
            graph_nodes += (uuid,)
        return InspectionRecord(
            record_id=record_id,
            producer="sophia",
            correlation=original.correlation,
            outcome=step.get("action", memory.get("status", "recorded")),
            references=tuple(references),
            detail=GraphDetail(
                operation=position.step,
                node_ids=graph_nodes,
                edge_ids=(edge_uuid,) if edge_uuid else (),
                selected=selected_ref,
                candidate_count=inspection.get("candidate_count"),
                distance=inspection.get("distance"),
                distance_measure=inspection.get("distance_measure"),
                cutoff=inspection.get("cutoff"),
            ),
        )

    @staticmethod
    def _bounded_interaction(
        life_id: str, entry: JournalReadRecord, record: InspectionRecord
    ) -> InspectionRecord | None:
        """Keep a bulk interaction bounded while leaving event detail intact."""
        truncated = False

        def limited(
            items: tuple[_InteractionItem, ...],
        ) -> tuple[_InteractionItem, ...]:
            nonlocal truncated
            if len(items) > _INTERACTION_LIST_LIMIT:
                truncated = True
            return items[:_INTERACTION_LIST_LIMIT]

        detail = record.detail
        if isinstance(detail, GraphDetail):
            detail = detail.model_copy(
                update={
                    "node_ids": limited(detail.node_ids),
                    "edge_ids": limited(detail.edge_ids),
                    "resolved_mentions": limited(detail.resolved_mentions),
                }
            )
        elif isinstance(detail, BindingDetail):
            detail = detail.model_copy(update={"bindings": limited(detail.bindings)})
        elif isinstance(detail, AssociationDetail):
            contribution = detail.contribution
            if contribution is not None:
                text = contribution.text
                if text is not None and len(text) > _INTERACTION_TEXT_LIMIT:
                    text = text[:_INTERACTION_TEXT_LIMIT]
                    truncated = True
                contribution = contribution.model_copy(
                    update={
                        "text": text,
                        "mentions": limited(contribution.mentions),
                    }
                )
            evidence = limited(detail.evidence)
            detail = detail.model_copy(
                update={
                    "cues": limited(detail.cues),
                    "evidence": evidence,
                    "evidence_truncated": (
                        detail.evidence_truncated
                        or len(evidence) < len(detail.evidence)
                    ),
                    "contribution": contribution,
                }
            )
        elif isinstance(detail, ContextDetail):
            detail = detail.model_copy(
                update={
                    "hcg_references": limited(detail.hcg_references),
                    "association_references": limited(detail.association_references),
                }
            )

        references = record.references
        if len(references) > _INTERACTION_LIST_LIMIT:
            # Preserve the real receipt link even when the preceding related
            # occurrence list alone exceeds the cap. Keep captured order.
            truncated = True
            whole = [
                index
                for index, ref in enumerate(references)
                if ref.kind == "retained_whole"
            ]
            others = [
                index
                for index, ref in enumerate(references)
                if ref.kind != "retained_whole"
            ]
            selected = sorted((*whole, *others)[:_INTERACTION_LIST_LIMIT])
            references = tuple(references[index] for index in selected)
        correlation = record.correlation.model_copy(
            update={"related_event_ids": limited(record.correlation.related_event_ids)}
        )
        record = record.model_copy(
            update={
                "detail": detail,
                "references": references,
                "correlation": correlation,
            }
        )
        if truncated:
            record = record.model_copy(
                update={
                    "availability": "partial",
                    "reason": " ".join(
                        part
                        for part in (
                            record.reason,
                            "Bulk interaction detail exceeds the field limit. Open the event for full evidence.",
                        )
                        if part
                    ),
                }
            )
        if len(record.model_dump_json().encode("utf-8")) <= _INTERACTION_RECORD_BYTES:
            return record

        # List limits alone cannot bound an individual captured string. Keep
        # the original event and receipt identities when possible.
        receipt_record, _ = _record(life_id, entry)
        summary = receipt_record.model_copy(
            update={
                "correlation": receipt_record.correlation.model_copy(
                    update={"related_event_ids": ()}
                ),
                "references": tuple(
                    ref
                    for ref in receipt_record.references
                    if ref.kind == "retained_whole"
                ),
                "availability": "partial",
                "reason": " ".join(
                    part
                    for part in (
                        record.reason,
                        "Bulk interaction exceeds the byte limit. Open the event for full evidence.",
                    )
                    if part
                ),
            }
        )
        if len(summary.model_dump_json().encode("utf-8")) > _INTERACTION_RECORD_BYTES:
            return None
        return summary

    def interactions(
        self,
        life_id: str,
        conversation_id: str | None,
        request_id: str | None,
        cursor: str | None,
        limit: int,
    ) -> InspectionPage:
        """Browse actual durable graph and association events with detailed material."""
        if not 1 <= limit <= 50:
            raise ValueError("invalid interaction page limit")
        after = 0
        upper = None
        if cursor is not None:
            position = _InteractionCursor.model_validate_json(_cursor_payload(cursor))
            if (position.life_id, position.conversation_id, position.request_id) != (
                life_id,
                conversation_id,
                request_id,
            ):
                raise ValueError("cursor belongs to a different interaction scope")
            after, upper = position.after_sequence, position.high_watermark
        interaction_roles = (
            "graph_annotation",
            "graph_bound_annotation",
            "association_query",
        )
        roles = (*interaction_roles, "system", "user", "assistant", "proposal")
        page = self._store.inspect_page(
            life_id,
            conversation_id=conversation_id,
            request_id=request_id,
            after_sequence=after,
            high_watermark=upper,
            limit=limit,
            roles=roles,
            include_payload=True,
        )
        if page is None:
            return InspectionPage(availability="unavailable", reason="life not found")

        records: list[InspectionRecord] = []
        incomplete = False
        omitted = False
        for entry in page.records:
            role = entry.properties.get("role")
            source = entry.properties.get("source")
            kind = entry.properties.get("experience_kind")
            if role is None:
                # The journal query includes unindexed legacy rows so the
                # scope and role can be verified against their actual payload.
                material = _experience(life_id, entry)
                if material is None:
                    incomplete = True
                    continue
                role = material.role
                source = material.source
                kind = material.kind.value
            dialogue_exchange = source == "hermes" and (
                kind in {"proposal", "output"}
                or (kind == "context" and role == "system")
            )
            if role not in interaction_roles and not dialogue_exchange:
                continue
            record, _ = _record(
                life_id, entry, include_detail=True, include_prepared_input=False
            )
            if (
                conversation_id is not None
                and record.correlation.conversation_id != conversation_id
            ) or (
                request_id is not None and record.correlation.request_id != request_id
            ):
                continue
            if isinstance(record.detail, AssociationDetail):
                record = self._association_inspection(life_id, entry, record)
            elif isinstance(record.detail, GraphDetail):
                record = self._graph_references(life_id, entry, record)
            elif isinstance(record.detail, ContextDetail):
                record = self._context_references(life_id, entry, record)
            elif (
                isinstance(record.detail, ReceiptDetail)
                and record.reason is None
                and (role in interaction_roles or kind == "context")
            ):
                record = record.model_copy(
                    update={
                        "availability": "partial",
                        "reason": "retained interaction has no typed stage detail",
                    }
                )
            bounded = self._bounded_interaction(life_id, entry, record)
            if bounded is None:
                # The complete identity itself can exceed the bulk wire cap.
                # The cursor still advances by the original journal page.
                incomplete = omitted = True
                continue
            incomplete = incomplete or bounded.availability != "available"
            records.append(bounded)

        next_cursor = (
            _encode_cursor(
                _InteractionCursor(
                    life_id=life_id,
                    conversation_id=conversation_id,
                    request_id=request_id,
                    after_sequence=page.next_sequence,
                    high_watermark=page.high_watermark,
                )
            )
            if page.next_sequence is not None
            else None
        )
        return InspectionPage(
            records=tuple(records),
            next_cursor=next_cursor,
            high_watermark=page.high_watermark,
            availability="partial" if incomplete else "available",
            reason=(
                "some retained interactions have incomplete evidence; oversized identities omitted"
                if omitted
                else (
                    "some retained interactions have incomplete evidence"
                    if incomplete
                    else None
                )
            ),
        )

    def _cached_query_reference(
        self,
        life_id: str,
        conversation_id: str | None,
        proposal_id: str,
        associated_id: object,
        before_sequence: int,
    ) -> EvidenceReference | None:
        """Confirm the cached proposal's committed query and bound annotation."""
        query_id = _event_id("association-query", proposal_id)
        bound_id = _event_id("graph-bound-annotation", proposal_id)
        entry = self._store.inspect_entry(life_id, query_id)
        if entry is None or entry.sequence >= before_sequence:
            return None
        receipt = _receipt(life_id, entry)
        query = _experience(life_id, entry)
        if (
            receipt is None
            or query is None
            or query.source != "sophia"
            or query.role != "association_query"
            or query.conversation_id != conversation_id
            or not query.related_event_ids
            or query.related_event_ids[0] != bound_id
        ):
            return None
        content = query.content
        if not isinstance(content, dict) or not isinstance(associated_id, str):
            return None
        if content.get("status") == "multiple":
            result = AssociationResult.model_validate(content)
            if not any(
                member.node_uuid == associated_id
                for group in result.groups
                for member in group.members
            ):
                return None
        else:
            associated = content.get("associated")
            if (
                content.get("status") != "accepted"
                or not isinstance(associated, dict)
                or associated.get("node_uuid") != associated_id
            ):
                return None
        bound_entry = self._store.inspect_entry(life_id, bound_id)
        if (
            bound_entry is None
            or bound_entry.sequence >= entry.sequence
            or _receipt(life_id, bound_entry) is None
        ):
            return None
        annotation = _experience(life_id, bound_entry)
        if (
            annotation is None
            or annotation.source != "sophia"
            or annotation.role != "graph_bound_annotation"
            or annotation.conversation_id != query.conversation_id
            or annotation.request_id != query.request_id
            or proposal_id not in annotation.related_event_ids
        ):
            return None
        material = annotation.content
        if (
            not isinstance(material, dict)
            or material.get("proposal_event_id") != proposal_id
        ):
            return None
        return EvidenceReference(
            kind="experience",
            id=query_id,
            life_id=life_id,
            digest=receipt.whole_digest,
            relation="cached_query",
        )

    def _context_references(
        self, life_id: str, entry: JournalReadRecord, record: InspectionRecord
    ) -> InspectionRecord:
        """Expose the cached reference identities recorded with the provider context."""
        assert isinstance(record.detail, ContextDetail)
        experience = _experience(life_id, entry)
        content = experience.content if experience is not None else None
        payload = content.get("payload") if isinstance(content, dict) else None
        context = payload.get("context") if isinstance(payload, dict) else None
        if not isinstance(context, list):
            return record.model_copy(
                update={
                    "availability": "partial",
                    "reason": "retained context does not identify the cached items",
                }
            )
        hcg: list[EvidenceReference] = []
        associations: list[EvidenceReference] = []
        truncated = False
        unresolved_query = False

        def reference(
            target: list[EvidenceReference], kind: str, identity: object, relation: str
        ) -> None:
            nonlocal truncated
            if not isinstance(identity, str) or not identity:
                return
            if len(hcg) + len(associations) >= 100:
                truncated = True
                return
            target.append(EvidenceReference(kind=kind, id=identity, relation=relation))

        for item in context:
            if not isinstance(item, dict):
                continue
            association = item.get("association")
            if isinstance(association, dict):
                if association.get("relation") == "recollection":
                    reference(
                        associations,
                        "experience",
                        association.get("cue_event_id"),
                        "cached_cue",
                    )
                proposal_id = association.get("query_event_id")
                reference(
                    associations,
                    "experience",
                    proposal_id,
                    "cached_query_proposal",
                )
                if isinstance(proposal_id, str) and proposal_id and not truncated:
                    verified = self._cached_query_reference(
                        life_id,
                        record.correlation.conversation_id,
                        proposal_id,
                        item.get("node_uuid"),
                        entry.sequence,
                    )
                    if verified is None:
                        unresolved_query = True
                    elif len(hcg) + len(associations) >= 100:
                        truncated = True
                    else:
                        associations.append(verified)
                evidence = association.get("evidence")
                if isinstance(evidence, list):
                    for support in evidence:
                        if isinstance(support, dict):
                            reference(
                                associations,
                                "experience",
                                support.get("annotation_event_id")
                                or support.get("event_id"),
                                "cached_support",
                            )
                            if truncated:
                                break
            else:
                reference(
                    hcg,
                    "graph_node",
                    item.get("node_uuid") or item.get("uuid"),
                    "cached_context",
                )
            if truncated:
                break
        detail = record.detail.model_copy(
            update={
                "hcg_references": tuple(hcg),
                "association_references": tuple(associations),
            }
        )
        updates: dict[str, object] = {"detail": detail}
        reasons = [
            reason
            for reason in (
                record.reason,
                (
                    "cached context references exceed the inspection limit"
                    if truncated
                    else None
                ),
                (
                    "cached association query occurrence could not be verified"
                    if unresolved_query
                    else None
                ),
            )
            if reason
        ]
        if truncated or unresolved_query:
            updates.update(
                availability="partial",
                reason=" ".join(reasons),
            )
        return record.model_copy(update=updates)

    @staticmethod
    def _group_references(
        life_id: str, entry: JournalReadRecord, record: InspectionRecord
    ) -> InspectionRecord:
        """Expose the selected sources independently of the capped recall candidates."""
        assert isinstance(record.detail, AssociationDetail)
        observed = _experience(life_id, entry)
        if observed is None:
            return record
        groups = AssociationResult.model_validate(observed.content).groups
        links = tuple(
            EvidenceReference(
                kind="inspection_record",
                id="association-group:"
                + _encode_cursor(
                    _AssociationGroupID(event_id=entry.event_id, index=index)
                ),
                life_id=life_id,
                digest=group.contribution.whole_digest,
                relation="selected_contribution",
                label=f"Occurrence {group.contribution.sequence} · {group.members[0].name[:100]}"
                + (
                    f" and {len(group.members) - 1} more"
                    if len(group.members) > 1
                    else ""
                ),
            )
            for index, group in enumerate(groups[:_GROUP_LIMIT])
        )
        truncated = len(groups) > len(links)
        return record.model_copy(
            update={
                # Keep selected sources ahead of the potentially long related-event list.
                "references": (*links, *record.references),
                "detail": record.detail.model_copy(
                    update={
                        "distinct_extra_count": sum(
                            len(group.members) for group in groups
                        ),
                        "evidence_truncated": record.detail.evidence_truncated
                        or truncated,
                    }
                ),
                "availability": "partial" if truncated else record.availability,
                "reason": (
                    (
                        f"Showing {len(links)} of {len(groups)} selected sources. "
                        "Open retained readback for all groups."
                    )
                    if truncated
                    else record.reason
                ),
            }
        )

    def _read_association_group(
        self, life_id: str, record_id: str
    ) -> InspectionRecord | None:
        """Project one actual contribution and just the members it supplied."""
        position = _AssociationGroupID.model_validate_json(
            _cursor_payload(record_id.removeprefix("association-group:"))
        )
        entry = self._store.inspect_entry(life_id, position.event_id)
        if entry is None or entry.receipt is None:
            return None
        occurrence = _experience(life_id, entry)
        if (
            occurrence is None
            or occurrence.role != "association_query"
            or occurrence.source != "sophia"
        ):
            return None
        result = AssociationResult.model_validate(occurrence.content)
        if position.index >= len(result.groups):
            return None
        group = result.groups[position.index]
        contribution = group.contribution
        support = next(
            ref
            for ref in result.evidence
            if ref.sequence == contribution.sequence
            and ref.event_id == contribution.annotation_event_id
        )
        original, _ = _record(life_id, entry)
        members = group.members[:_INTERACTION_LIST_LIMIT]
        text = contribution.text
        truncated = (
            len(group.members) > len(members)
            or len(contribution.mentions) > _INTERACTION_LIST_LIMIT
            or len(result.cues) > _INTERACTION_LIST_LIMIT
            or (text is not None and len(text) > _INTERACTION_TEXT_LIMIT)
        )
        detail = AssociationDetail.model_validate(
            {
                "status": "selected_contribution",
                "cues": [
                    ref.model_dump() for ref in result.cues[:_INTERACTION_LIST_LIMIT]
                ],
                "distinct_extra_count": len(group.members),
                "evidence": [support.model_dump()],
                "evidence_truncated": truncated,
                "contribution": contribution.model_copy(
                    update={
                        "text": (
                            text[:_INTERACTION_TEXT_LIMIT] if text is not None else None
                        ),
                        "mentions": contribution.mentions[:_INTERACTION_LIST_LIMIT],
                    }
                ).model_dump(mode="json"),
            }
        )
        return InspectionRecord(
            record_id=record_id,
            producer="sophia",
            correlation=original.correlation.model_copy(
                update={
                    "related_event_ids": tuple(
                        event
                        for event in original.correlation.related_event_ids
                        if event == support.event_id
                    )[:1]
                }
            ),
            outcome=detail.status,
            detail=detail,
            availability="partial" if truncated else "available",
            reason=(
                "Selected source exceeds the field limit. Open query readback for full evidence."
                if truncated
                else None
            ),
            references=(
                EvidenceReference(
                    kind="experience",
                    id=entry.event_id,
                    life_id=life_id,
                    relation="association_query",
                ),
                *(
                    EvidenceReference(
                        kind="graph_node",
                        id=ref.node_uuid,
                        life_id=life_id,
                        label=ref.name,
                        relation="selected_member",
                    )
                    for ref in members
                ),
            ),
        )

    def _association_inspection(
        self, life_id: str, entry: JournalReadRecord, record: InspectionRecord
    ) -> InspectionRecord:
        if (
            isinstance(record.detail, AssociationDetail)
            and record.detail.status == "multiple"
        ):
            record = self._group_references(life_id, entry, record)
        if self._association_reader is None or not record.correlation.related_event_ids:
            return record
        bound = self._store.inspect_entry(
            life_id, record.correlation.related_event_ids[0]
        )
        if bound is None:
            return record
        annotation = _experience(life_id, bound)
        if annotation is None or annotation.role != "graph_bound_annotation":
            return record
        content = annotation.content
        if not isinstance(content, dict) or not isinstance(
            content.get("proposal_event_id"), str
        ):
            return record
        proposal_id = content["proposal_event_id"]
        assert isinstance(proposal_id, str)
        plan = self._association_reader(life_id, proposal_id)
        if not isinstance(plan, AssociationDeliveryPlan) or plan.inspection is None:
            return record
        observed = _experience(life_id, entry)
        if observed is None or plan.result.model_dump(mode="json") != observed.content:
            raise CorruptExperienceStore(
                "prepared association disagrees with retained decision"
            )
        assert isinstance(record.detail, AssociationDetail)
        metrics = plan.inspection
        candidates = (
            tuple(
                AssociationCandidate.model_validate(
                    {
                        **candidate.model_dump(exclude={"extras_omitted_count"}),
                        "extras_truncated": candidate.extras_omitted_count > 0,
                    }
                )
                for candidate in metrics.candidates
            )
            if metrics.candidates is not None
            else None
        )
        detail = AssociationDetail.model_validate(
            {
                **record.detail.model_dump(),
                "before_sequence": metrics.before_sequence,
                "candidate_count": metrics.matched_count,
                "earlier_count": metrics.earlier_count,
                "same_conversation_count": metrics.same_conversation_count,
                "distinct_request_count": metrics.distinct_request_count,
                "eligible_count": metrics.eligible_count,
                "distinct_extra_count": metrics.distinct_extra_count,
                "duration_ms": metrics.duration_ms,
                "candidates": candidates,
                "candidates_omitted_count": metrics.candidates_omitted_count,
                "candidates_truncated": bool(metrics.candidates_omitted_count),
                "recall_minimum": metrics.recall_minimum,
                "score_availability": metrics.score_availability,
                "qualification_rule": "exact retained cues; earlier same-conversation distinct request; graph-bound annotation; distinct grounded mentions",
            }
        )
        return record.model_copy(update={"detail": detail})

    def readback(self, life_id: str, event_id: str) -> InspectionReadback | None:
        entry = self._store.inspect_entry(life_id, event_id)
        if entry is None:
            return None
        record, receipt = _record(life_id, entry)
        assert isinstance(record.detail, ReceiptDetail)
        decoded = None
        if (
            receipt is not None
            and self._coordinator is not None
            and self._coordinator.life_id == life_id
            and self._coordinator.available
        ):
            try:
                decoded = self._coordinator.readback(receipt)
            except OwnershipError:
                pass
        if decoded is None:
            return InspectionReadback(
                record_id=event_id,
                correlation=record.correlation,
                availability="unavailable",
                reason="verified live occurrence unavailable",
                source="unavailable",
                receipt=record.detail,
            )
        source = _experience(life_id, entry)
        if source != decoded.experience:
            raise CorruptExperienceStore(
                "retained readback disagrees with journal material"
            )
        return InspectionReadback(
            record_id=event_id,
            correlation=record.correlation,
            availability="available",
            source="verified_retained",
            receipt=record.detail,
            content=decoded.experience.content,
        )

    def read_vector(
        self, life_id: str, event_id: str, kind: VectorKind, index: int
    ) -> InspectionVectorReadback | None:
        """Read exact complex coordinates from the same verified retained occurrence."""
        entry = self._store.inspect_entry(life_id, event_id)
        if entry is None:
            return None
        record, receipt = _record(life_id, entry)
        retained_pair = None
        if (
            receipt is not None
            and self._coordinator is not None
            and self._coordinator.life_id == life_id
            and self._coordinator.available
        ):
            try:
                retained_pair = self._coordinator.readback_with_vectors(receipt)
            except OwnershipError:
                pass
        if retained_pair is None:
            return InspectionVectorReadback(
                record_id=event_id,
                correlation=record.correlation,
                availability="unavailable",
                reason="verified live occurrence unavailable",
                source="unavailable",
            )
        decoded, retained = retained_pair
        if _experience(life_id, entry) != decoded.experience:
            raise CorruptExperienceStore(
                "retained vector readback disagrees with journal material"
            )
        if kind in ("outer_whole", "material_whole", "time"):
            if index != 0:
                raise VectorSelectionError(
                    "whole and time representations have index zero"
                )
            tensor = {
                "outer_whole": retained.whole,
                "material_whole": retained.material_whole,
                "time": retained.time_vector,
            }[kind]
        else:
            members = retained.material if kind == "material_member" else retained.cues
            if not 0 <= index < len(members):
                raise VectorSelectionError(
                    "member index is outside the retained occurrence"
                )
            tensor = members[index]
        if tensor is None or not torch.isfinite(tensor).all():
            return InspectionVectorReadback(
                record_id=event_id,
                correlation=record.correlation,
                availability="unavailable",
                reason="selected retained vector unavailable or nonfinite",
                source="unavailable",
            )
        digest = content_digest(tensor)
        flattened = tensor.detach().cpu().reshape(-1)
        vector = InspectionVector(
            kind=kind,
            index=index,
            width=flattened.numel(),
            dtype=str(flattened.dtype).removeprefix("torch."),
            digest=digest,
            real=tuple(flattened.real.tolist()),
            imaginary=(
                tuple(flattened.imag.tolist()) if flattened.is_complex() else None
            ),
        )
        return InspectionVectorReadback(
            record_id=event_id,
            correlation=record.correlation,
            availability="available",
            source="verified_retained",
            codec_version=retained.receipt.codec_version,
            outer_whole_digest=retained.receipt.whole_digest,
            material_whole_digest=retained.receipt.material_digest,
            material_member_count=len(retained.material),
            cue_member_count=len(retained.cues),
            vector=vector,
        )
