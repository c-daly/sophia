"""Read-only projection of the life journal and actual cognitive decisions."""

from __future__ import annotations

import base64
import binascii
import json
from collections.abc import Callable
from typing import Any, Literal

from logos_observability.cognition import (
    AssociationDetail,
    BindingDetail,
    BodyDetail,
    CognitiveCorrelation,
    ContextDetail,
    EvidenceReference,
    GraphDetail,
    InspectionDetail,
    InspectionPage,
    InspectionReadback,
    InspectionRecord,
    InspectionScope,
    InspectionScopePage,
    ReceiptDetail,
)
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from sophia.cognition.experience import AdmissionReceipt, Experience
from sophia.cognition.experience_service import ExperienceCoordinator
from sophia.cognition.experience_store import (
    CorruptExperienceStore,
    JournalReadRecord,
    Neo4jExperienceStore,
    OwnershipError,
)
from sophia.operational_inspection import OperationalInspectionRecorder
from sophia.ingestion.association_store import (
    AssociationDeliveryPlan,
    StoredAssociationPlan,
)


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


class _ScopeCursor(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    kind: Literal["life", "conversation", "request"]
    life_id: str | None
    conversation_id: str | None
    after_id: str


class _GraphStepID(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    event_id: str
    step: str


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


def _receipt_detail(
    receipt: AdmissionReceipt | None, metadata: dict[str, object]
) -> ReceiptDetail:
    properties = {
        name: metadata.get(name) for name in ("experience_kind", "source", "role")
    }
    if receipt is not None:
        properties.update(
            receipt.model_dump(
                exclude={"life_id", "event_id", "sequence", "occurred_at"}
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
    derived: dict[str, object] = {
        "conversation_id": experience.conversation_id,
        "request_id": experience.request_id,
        "experience_kind": experience.kind.value,
        "source": experience.source,
        "role": experience.role,
        "occurred_at": experience.occurred_at.isoformat(),
        "produced_at": (
            experience.produced_at.isoformat() if experience.produced_at else None
        ),
        "related_event_ids": list(experience.related_event_ids),
    }
    if indexed["conversation_id"] is not None and indexed != derived:
        raise CorruptExperienceStore("journal inspection index disagrees with payload")
    return derived


def _details(experience: Experience) -> tuple[InspectionDetail, str] | None:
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
                    **content,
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
                        "prepared_input": payload if prepared else None,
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
    life_id: str, entry: JournalReadRecord, *, include_detail: bool = False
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
            observed = _details(experience)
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

    def event(self, life_id: str, event_id: str) -> InspectionRecord | None:
        entry = self._store.inspect_entry(life_id, event_id)
        if entry is None:
            if event_id.startswith(("delivery-stage:", "operation-stage:")):
                if self._operations is not None and self._operations.life_id == life_id:
                    return self._operations.get(event_id)
            elif event_id.startswith("graph-step:"):
                return self._read_graph_step(life_id, event_id)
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
            outcome=step.get("action", "recorded"),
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

    def _association_inspection(
        self, life_id: str, entry: JournalReadRecord, record: InspectionRecord
    ) -> InspectionRecord:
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
                "qualification_rule": "exact retained cues; earlier same-conversation distinct request; graph-bound annotation; one distinct extra",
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
