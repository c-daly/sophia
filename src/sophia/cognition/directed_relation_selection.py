"""Select an exact, attributed HCG edge and retain the observed graph snapshot.

The bounded policy answers a single-ended directed lookup. It reports a graph
record, with its original direction, even for a seeded record without a source
occurrence. Proposal-derived records require independently retained earlier
user material. A graph record alone is never a world assertion.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from threading import RLock
from typing import Any, Literal, TypedDict
from uuid import NAMESPACE_URL, uuid5

from logos_events.language import (
    AbstainAct,
    DeferAct,
    DirectedClaim,
    EntityTerm,
    GraphEvidence,
    InformAct,
    first_decision_id,
    user_generation as generation_for,
    user_observation_id,
)
from neo4j import Driver, Query
from neo4j.exceptions import DriverError, Neo4jError
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter, ValidationError

from sophia.cognition.experience import (
    AdmissionReceipt,
    Experience,
    ExperienceKind,
    canonical_json,
)
from sophia.cognition.experience_service import ExperienceCoordinator
from sophia.cognition.experience_store import (
    CorruptExperienceStore,
    JournalConflictError,
)
from sophia.cognition.language_decisions import DecisionJournalReader
from sophia.hcg_client.confidence import QUALIFIERS, REPORTS

Direction = Literal["outgoing", "incoming"]
_MAX_RECORDS = 16
_MAX_SNAPSHOT_BYTES = 65_536
_ROLE: Literal["directed_relation_snapshot"] = "directed_relation_snapshot"
_PROVENANCE_FIELDS = (
    "proposal_processing_life_id",
    "proposal_processing_id",
    "proposal_processing_step",
    "experience_event_id",
    "experience_request_id",
    "experience_conversation_id",
    "experience_role",
    "experience_occurred_at",
    "experience_related_event_ids",
)
Disposition = Literal[
    "eligible", "current_request", "imagined", "unasserted", "unverified"
]


class _InvalidGraph(ValueError):
    pass


class _SnapshotRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    record_id: str
    subject: EntityTerm
    object: EntityTerm
    relation: str
    properties: dict[str, JsonValue]
    disposition: Disposition
    origins: tuple[str, ...] = ()


class _Snapshot(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["directed_relation_snapshot"] = _ROLE
    anchor_uuid: str
    relation: str
    direction: Direction
    generation: str
    basis_event_id: str
    status: Literal["complete", "unavailable", "inconsistent", "overflow"]
    records: tuple[_SnapshotRecord, ...] = ()


class _SnapshotFields(TypedDict):
    anchor_uuid: str
    relation: str
    direction: Direction
    generation: str
    basis_event_id: str


@dataclass(frozen=True)
class DirectedRelationSelection:
    act: InformAct | AbstainAct | DeferAct
    evidence: tuple[GraphEvidence, ...]
    basis: AdmissionReceipt
    decided_at: datetime


def _digest(record: _SnapshotRecord) -> str:
    return hashlib.sha256(
        canonical_json(record.model_dump(mode="json")).encode()
    ).hexdigest()


def _snapshot_id(life: str, conversation: str, request: str, generation: str) -> str:
    decision_id = first_decision_id(life, conversation, request, generation)
    return str(uuid5(NAMESPACE_URL, f"sophia:directed-relation-snapshot:{decision_id}"))


class DirectedRelationSelector:
    """Read one bounded relation query and reuse the exact retained result on retry."""

    def __init__(
        self,
        driver: Driver,
        database: str,
        experiences: ExperienceCoordinator,
        journal: DecisionJournalReader,
    ) -> None:
        self._driver = driver
        self._database = database
        self._experiences = experiences
        self._journal = journal
        self._lock = RLock()

    def _read(self, event_id: str) -> tuple[Experience, AdmissionReceipt] | None:
        life = self._experiences.life_id
        entry = self._journal.inspect_entry(life, event_id)
        if entry is None:
            return None
        if entry.receipt is None or entry.payload is None:
            raise CorruptExperienceStore(
                "required graph evidence occurrence is incomplete"
            )
        receipt = AdmissionReceipt.model_validate_json(entry.receipt)
        retained = self._experiences.readback(receipt).experience
        journal_material = Experience.from_wire_text(
            json.loads(entry.payload)["experience"]
        )
        if (receipt.life_id, receipt.event_id, receipt.sequence) != (
            life,
            event_id,
            entry.sequence,
        ) or retained != journal_material:
            raise CorruptExperienceStore(
                "retained graph evidence disagrees with journal"
            )
        return retained, receipt

    def _query(
        self, anchor: str, relation: str, direction: Direction
    ) -> list[dict[str, Any]]:
        # Check both structural and denormalized anchor references so malformed
        # topology cannot silently turn into an apparently empty answer.
        side, linkage = (
            ("source", "FROM") if direction == "outgoing" else ("target", "TO")
        )
        query = f"""
        MATCH (anchor:Node {{uuid: $anchor}})
        OPTIONAL MATCH (edge:Node&!WithdrawnRelationship {{relation: $relation}})
        WHERE edge.{side} = $anchor OR EXISTS {{ MATCH (edge)-[:{linkage}]->(anchor) }}
        RETURN anchor.uuid AS anchor, properties(edge) AS properties,
               EXISTS {{
                   MATCH (r:SophiaRelationshipReport {{
                       life_id:edge.proposal_processing_life_id, processing_id:edge.proposal_processing_id,
                       step:edge.proposal_processing_step, edge:edge.uuid, source:edge.source,
                       relation:edge.relation, target:edge.target,
                       supports:true, pending:false, disposition:'asserted'
                   }})
               }} AS confirmed_report,
               [(edge)-[:FROM]->(s) | {{uuid: s.uuid, name: s.name, labels: labels(s)}}] AS sources,
               [(edge)-[:TO]->(t) | {{uuid: t.uuid, name: t.name, labels: labels(t)}}] AS targets
        ORDER BY edge.uuid LIMIT $limit
        """
        with self._driver.session(database=self._database) as session:
            return session.run(
                Query(query, timeout=5.0),
                anchor=anchor,
                relation=relation,
                limit=_MAX_RECORDS + 1,
            ).data()

    def _prior(
        self, event_id: str, basis: AdmissionReceipt, now: datetime
    ) -> Experience:
        retained = self._read(event_id)
        if (
            retained is None
            or retained[1].sequence > basis.sequence
            or retained[0].occurred_at > now
        ):
            raise _InvalidGraph("graph provenance is absent from the prior basis")
        return retained[0]

    def _provenance(
        self,
        properties: dict[str, JsonValue],
        record: _SnapshotRecord,
        conversation_id: str,
        request_id: str,
        basis: AdmissionReceipt,
        now: datetime,
        *,
        confirmed_report: bool = False,
    ) -> tuple[
        Disposition,
        tuple[str, ...],
    ]:
        if (
            properties.get("experience_request_id") == request_id
            and properties.get("experience_conversation_id") == conversation_id
        ):
            return "current_request", ()
        if properties.get("derivation") == "imagined" or properties.get(
            "experience_role"
        ) in ("assistant", "reply", "assistant_reply", "output"):
            return "imagined", ()
        if properties.get("assertion") in ("unasserted", "denied"):
            # A question or denial supplies no positive answer. Other
            # independently supported records can still answer the query.
            return "unasserted", ()
        if (
            QUALIFIERS.intersection(properties)
            or properties.get("assertion", "affirmed") != "affirmed"
        ):
            # This first renderer expresses an unqualified record relationship.
            # Decline records whose additional semantic qualifiers need interpretation.
            return "unverified", ()
        if not any(field in properties for field in _PROVENANCE_FIELDS):
            return "eligible", ()
        proposal_id = properties.get("experience_event_id")
        step = properties.get("proposal_processing_step")
        if (
            not isinstance(proposal_id, str)
            or properties.get("proposal_processing_id") != proposal_id
            or properties.get("proposal_processing_life_id") != basis.life_id
            or properties.get("derivation") != "observed"
            or properties.get("experience_role") != "user"
            or not isinstance(step, str)
            or not step.startswith("edge:")
            or not step[5:].isdigit()
        ):
            return "unverified", ()
        try:
            proposal = self._prior(proposal_id, basis, now)
            if (proposal.conversation_id, proposal.request_id) == (
                conversation_id,
                request_id,
            ):
                return "current_request", ()
            if (
                proposal.kind != ExperienceKind.PROPOSAL
                or proposal.source != "hermes"
                or proposal.role != "user"
                or proposal.request_id != properties.get("experience_request_id")
                or proposal.conversation_id
                != properties.get("experience_conversation_id")
            ):
                raise _InvalidGraph("record origin differs from retained proposal")
            origin_id = user_observation_id(
                proposal.conversation_id, proposal.request_id
            )
            observation = self._prior(origin_id, basis, now)
            if (
                origin_id not in proposal.related_event_ids
                or observation.kind != ExperienceKind.OBSERVATION
                or observation.role != "user"
                or observation.source != "hermes"
                or (observation.conversation_id, observation.request_id)
                != (proposal.conversation_id, proposal.request_id)
            ):
                raise _InvalidGraph("record lacks an earlier user observation")
            annotation_id = str(
                uuid5(NAMESPACE_URL, f"sophia:graph-result:{proposal_id}")
            )
            annotation = self._prior(annotation_id, basis, now)
            if (
                annotation.source != "sophia"
                or annotation.role != "graph_annotation"
                or annotation.kind != ExperienceKind.PROCESSING_RESULT
                or proposal_id not in annotation.related_event_ids
                or (annotation.conversation_id, annotation.request_id)
                != (proposal.conversation_id, proposal.request_id)
            ):
                raise _InvalidGraph("record lacks completed graph provenance")
            material = proposal.content
            annotation_material = annotation.content
            if not isinstance(material, dict) or not isinstance(
                annotation_material, dict
            ):
                raise _InvalidGraph("graph provenance has invalid material")
            payload, result = material.get("payload"), annotation_material.get("result")
            if not isinstance(payload, dict) or not isinstance(result, dict):
                raise _InvalidGraph("graph provenance lacks proposal and result")
            observed_material = observation.content
            observed_payload = (
                observed_material.get("payload")
                if isinstance(observed_material, dict)
                else None
            )
            if (
                not isinstance(observed_payload, dict)
                or not isinstance(observed_payload.get("text"), str)
                or payload.get("raw_text") != observed_payload["text"]
            ):
                raise _InvalidGraph("proposal text differs from its user observation")
            if (
                payload.get("proposal_id") != proposal_id
                or annotation_material.get("proposal_id") != proposal_id
                or annotation_material.get("status") != "completed"
            ):
                raise _InvalidGraph(
                    "graph provenance does not confirm completed proposal"
                )
            proposed_edges, mentions = payload.get("proposed_edges"), result.get(
                "resolved_mentions"
            )
            stored_edges = result.get("stored_edge_ids")
            index = int(step[5:])
            if (
                not isinstance(proposed_edges, list)
                or index >= len(proposed_edges)
                or not isinstance(mentions, list)
                or not isinstance(stored_edges, list)
                # A deferred teaching is confirmed by the completed maintenance
                # receipt. The original proposal result stays immutable.
                or (record.record_id not in stored_edges and not confirmed_report)
            ):
                raise _InvalidGraph("graph result does not confirm this record")
            edge = proposed_edges[index]
            if not isinstance(edge, dict) or edge.get("relation") != record.relation:
                raise _InvalidGraph("proposal relation disagrees with graph record")
            for field, expected in (
                ("source_name", record.subject.ref),
                ("target_name", record.object.ref),
            ):
                identities = {
                    mention.get("node_uuid")
                    for mention in mentions
                    if isinstance(mention, dict)
                    and mention.get("name") == edge.get(field)
                    and isinstance(mention.get("node_uuid"), str)
                }
                if identities != {expected}:
                    raise _InvalidGraph(
                        "proposal endpoint differs from recorded identity"
                    )
            qualifiers = edge.get("properties")
            if isinstance(qualifiers, dict) and (
                QUALIFIERS.intersection(qualifiers)
                or qualifiers.get("assertion", "affirmed") != "affirmed"
            ):
                raise _InvalidGraph("proposal carries unsupported semantic qualifiers")
        except _InvalidGraph:
            return "unverified", ()
        return "eligible", (
            observation.event_id,
            proposal.event_id,
            annotation.event_id,
        )

    def _capture(
        self,
        anchor: str,
        relation: str,
        direction: Direction,
        conversation_id: str,
        request_id: str,
        generation: str,
        basis: AdmissionReceipt,
    ) -> _Snapshot:
        common: _SnapshotFields = {
            "anchor_uuid": anchor,
            "relation": relation,
            "direction": direction,
            "generation": generation,
            "basis_event_id": basis.event_id,
        }
        try:
            rows = self._query(anchor, relation, direction)
        except (Neo4jError, DriverError, OSError, TimeoutError):
            return _Snapshot(**common, status="unavailable")
        if len(rows) > _MAX_RECORDS:
            return _Snapshot(**common, status="overflow")
        if not rows or any(row.get("anchor") != anchor for row in rows):
            return _Snapshot(**common, status="inconsistent")
        records: list[_SnapshotRecord] = []
        now = datetime.now(UTC)
        try:
            for row in rows:
                raw = row["properties"]
                if raw is None:
                    if len(rows) != 1:
                        raise _InvalidGraph("mixed empty and nonempty graph rows")
                    continue
                properties = TypeAdapter(dict[str, JsonValue]).validate_python(
                    raw, strict=True
                )
                properties.pop(REPORTS, None)
                properties.pop("__sophia_revision", None)
                properties.pop("confidence_source_for", None)
                sources, targets = row["sources"], row["targets"]
                if len(sources) != 1 or len(targets) != 1:
                    raise _InvalidGraph("record has ambiguous structural endpoints")
                source, target = sources[0], targets[0]
                if (
                    "Node" not in source["labels"]
                    or "Node" not in target["labels"]
                    or properties.get("source") != source["uuid"]
                    or properties.get("target") != target["uuid"]
                    or properties.get("relation") != relation
                    or (source if direction == "outgoing" else target)["uuid"] != anchor
                ):
                    raise _InvalidGraph("edge topology disagrees with record identity")
                record_id = properties.get("uuid")
                if not isinstance(record_id, str):
                    raise _InvalidGraph("edge identity is missing")
                record = _SnapshotRecord(
                    record_id=record_id,
                    relation=relation,
                    subject=EntityTerm(ref=source["uuid"], label=source["name"]),
                    object=EntityTerm(ref=target["uuid"], label=target["name"]),
                    properties=properties,
                    disposition="unverified",
                )
                if (
                    not record.record_id
                    or len(record.record_id) > 512
                    or any(
                        prior.record_id == record.record_id
                        or (
                            prior.subject.ref == record.subject.ref
                            and prior.object.ref == record.object.ref
                        )
                        for prior in records
                    )
                ):
                    raise _InvalidGraph("duplicate or invalid reified edge identity")
                disposition, origins = self._provenance(
                    properties,
                    record,
                    conversation_id,
                    request_id,
                    basis,
                    now,
                    confirmed_report=row.get("confirmed_report") is True,
                )
                records.append(
                    record.model_copy(
                        update={"disposition": disposition, "origins": origins}
                    )
                )
        except (KeyError, TypeError, ValueError):
            snapshot = _Snapshot(
                **common, status="inconsistent", records=tuple(records)
            )
        else:
            snapshot = _Snapshot(**common, status="complete", records=tuple(records))
        if (
            len(canonical_json(snapshot.model_dump(mode="json")).encode())
            > _MAX_SNAPSHOT_BYTES
        ):
            return _Snapshot(**common, status="overflow")
        return snapshot

    @staticmethod
    def _outcome(
        snapshot: _Snapshot, receipt: AdmissionReceipt
    ) -> DirectedRelationSelection:
        records = tuple(
            record for record in snapshot.records if record.disposition == "eligible"
        )
        evidence: tuple[GraphEvidence, ...] = ()
        act: InformAct | AbstainAct | DeferAct
        if snapshot.status != "complete" or any(
            record.disposition == "unverified" for record in snapshot.records
        ):
            act = DeferAct(reason="directed graph evidence is incomplete or unverified")
        elif not records:
            act = AbstainAct(reason="insufficient_evidence")
        elif len(records) > 1:
            act = AbstainAct(reason="ambiguous_reference")
        else:
            record = records[0]
            digest = _digest(record)
            support = GraphEvidence(
                ref=f"hcg-edge:{digest}",
                record_id=record.record_id,
                record_kind="edge",
                snapshot_digest=digest,
                source_event_id=receipt.event_id,
            )
            evidence = (support,)
            act = InformAct(
                claims=(
                    DirectedClaim(
                        claim_id=f"graph-claim:{digest}",
                        subject=record.subject,
                        predicate=EntityTerm(
                            ref=record.relation, label=record.relation
                        ),
                        object=record.object,
                        scope="record",
                        attribution=f"the retained HCG edge record {record.record_id}",
                        support_refs=(support.ref,),
                    ),
                )
            )
        return DirectedRelationSelection(act, evidence, receipt, receipt.occurred_at)

    def select(
        self,
        *,
        anchor_uuid: str,
        relation: str,
        direction: Direction,
        conversation_id: str,
        request_id: str,
        user_generation: str,
        basis: AdmissionReceipt,
        grounding_annotation: AdmissionReceipt | None = None,
    ) -> DirectedRelationSelection:
        if (
            direction not in ("outgoing", "incoming")
            or not anchor_uuid.strip()
            or len(anchor_uuid) > 512
            or not relation.strip()
            or len(relation) > 512
        ):
            raise ValueError("invalid grounded directed relation intent")
        life = self._experiences.life_id
        snapshot_id = _snapshot_id(life, conversation_id, request_id, user_generation)
        with self._lock:
            self._experiences.ensure_ready()
            if grounding_annotation is not None:
                grounded = self._read(grounding_annotation.event_id)
                if (
                    grounded is None
                    or grounded[1] != grounding_annotation
                    or grounding_annotation.sequence > basis.sequence
                    or grounding_annotation.occurred_at > datetime.now(UTC)
                    or grounding_annotation.life_id != life
                    or grounded[0].source != "sophia"
                    or grounded[0].kind != ExperienceKind.PROCESSING_RESULT
                    or grounded[0].role != "graph_annotation"
                    or (grounded[0].conversation_id, grounded[0].request_id)
                    != (conversation_id, request_id)
                ):
                    raise ValueError(
                        "directed selection grounding annotation disagrees"
                    )
            existing = self._read(snapshot_id)
            if existing is None:
                origin = self._read(user_observation_id(conversation_id, request_id))
                basis_material = self._experiences.readback(basis)
                if (
                    basis.life_id != life
                    or basis.occurred_at > datetime.now(UTC)
                    or origin is None
                    or origin[1].sequence > basis.sequence
                    or origin[0].source != "hermes"
                    or origin[0].role != "user"
                    or origin[0].kind != ExperienceKind.OBSERVATION
                    or (origin[0].conversation_id, origin[0].request_id)
                    != (conversation_id, request_id)
                    or generation_for(
                        conversation_id, request_id, origin[0].occurred_at
                    )
                    != user_generation
                    or basis_material.receipt != basis
                    or (
                        basis_material.experience.conversation_id,
                        basis_material.experience.request_id,
                    )
                    != (conversation_id, request_id)
                ):
                    raise ValueError(
                        "directed selection basis does not identify the observed request"
                    )
                snapshot = self._capture(
                    anchor_uuid,
                    relation,
                    direction,
                    conversation_id,
                    request_id,
                    user_generation,
                    basis,
                )
                occurred_at = datetime.now(UTC)
                origins = (
                    basis.event_id,
                    origin[0].event_id,
                    *(
                        (grounding_annotation.event_id,)
                        if grounding_annotation is not None
                        else ()
                    ),
                    *(event for record in snapshot.records for event in record.origins),
                )
                occurrence = Experience(
                    life_id=life,
                    event_id=snapshot_id,
                    conversation_id=conversation_id,
                    request_id=request_id,
                    source="sophia",
                    role=_ROLE,
                    kind=ExperienceKind.PROCESSING_RESULT,
                    occurred_at=occurred_at,
                    produced_at=occurred_at,
                    related_event_ids=tuple(dict.fromkeys(origins)),
                    content_json=canonical_json(snapshot.model_dump(mode="json")),
                )
                try:
                    receipt = self._experiences.admit(occurrence)
                except JournalConflictError:
                    # A second writer may have captured a graph update. Only
                    # the first committed snapshot defines this request.
                    existing = self._read(snapshot_id)
                else:
                    self._experiences.verify_admission(
                        occurrence, receipt, inspect=self._journal.inspect_entry
                    )
                    existing = occurrence, receipt
                if existing is None:
                    raise CorruptExperienceStore(
                        "directed snapshot admission was not retained"
                    )
            retained, receipt = existing
            snapshot = _Snapshot.model_validate(retained.content)
            if (
                retained.role != _ROLE
                or retained.source != "sophia"
                or (retained.conversation_id, retained.request_id)
                != (conversation_id, request_id)
                or (
                    grounding_annotation is not None
                    and grounding_annotation.event_id not in retained.related_event_ids
                )
                or (
                    snapshot.anchor_uuid,
                    snapshot.relation,
                    snapshot.direction,
                    snapshot.generation,
                    snapshot.basis_event_id,
                )
                != (anchor_uuid, relation, direction, user_generation, basis.event_id)
            ):
                raise ValueError("conflicting directed relation snapshot request")
            return self._outcome(snapshot, receipt)

    def verify_graph_evidence(self, evidence: GraphEvidence) -> bool:
        """Verify the original selected record against its actual retained occurrence."""
        if evidence.record_kind != "edge" or evidence.source_event_id is None:
            return False
        try:
            retained = self._read(evidence.source_event_id)
            if retained is None:
                return False
            experience, receipt = retained
            if (
                experience.source != "sophia"
                or experience.role != _ROLE
                or experience.kind != ExperienceKind.PROCESSING_RESULT
            ):
                return False
            snapshot = _Snapshot.model_validate(experience.content)
            if experience.event_id != _snapshot_id(
                experience.life_id,
                experience.conversation_id,
                experience.request_id,
                snapshot.generation,
            ):
                return False
            return evidence in self._outcome(snapshot, receipt).evidence
        except (ValidationError, ValueError, CorruptExperienceStore):
            return False
