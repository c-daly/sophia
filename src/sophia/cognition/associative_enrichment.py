"""Select one additional grounded mention from recalled experiences."""

from __future__ import annotations

from collections.abc import Callable
from time import perf_counter
from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from sophia.cognition.experience import (
    WIDTH,
    DecodedExperience,
    Experience,
    ExperienceKind,
)
from sophia.cognition.experience_service import ExperienceCoordinator
from sophia.cognition.graph_bindings import (
    GraphBinding,
    GraphBindingIntegrityError,
    GraphBindingRef,
    GraphBindingRegistry,
)
from sophia.cognition.tensors import byte_equal, content_digest

AssociationStatus = Literal[
    "accepted", "no_cue", "miss", "ambiguous", "invalid", "unavailable"
]


class AssociationQueryInspection(BaseModel):
    """Actual filtering counts for an observed query, independent of its result."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    before_sequence: int
    matched_count: int | None = None
    earlier_count: int | None = None
    same_conversation_count: int | None = None
    distinct_request_count: int | None = None
    eligible_count: int | None = None
    distinct_extra_count: int | None = None
    duration_ms: float | None = None


class GraphAnnotation(BaseModel):
    """Retain actual proposal material, graph outcome and its independent cue order."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    proposal_event_id: str = Field(min_length=1)
    proposal: dict[str, JsonValue]
    graph_result: dict[str, JsonValue]
    bindings: tuple[GraphBindingRef, ...]
    bindings_complete: bool


class AssociationEvidence(BaseModel):
    """An exact reference to an occurrence decoded from its retained members."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str
    proposal_event_id: str | None
    sequence: int = Field(gt=0)
    whole_digest: str
    material_members_digest: str
    cue_members_digest: str


class AssociationMention(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    node_uuid: str
    name: str
    type: str


class AssociationContribution(BaseModel):
    """One actual decoded supporting proposal for the selected shared mention."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str
    annotation_event_id: str
    sequence: int = Field(gt=0)
    whole_digest: str
    occurred_at: str
    source: str
    role: str
    text: str | None
    mentions: tuple[AssociationMention, ...]


class AssociationResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    status: AssociationStatus
    cues: tuple[GraphBindingRef, ...]
    associated: GraphBindingRef | None = None
    evidence: tuple[AssociationEvidence, ...] = ()
    matched_count: int = Field(default=0, ge=0)
    supporting_count: int = Field(default=0, ge=0)
    contribution: AssociationContribution | None = None
    reason: str | None = None

    @model_validator(mode="after")
    def validate_contribution(self) -> AssociationResult:
        if self.matched_count < len(self.evidence):
            raise ValueError(
                "eligible evidence exceeds the number of recalled occurrences"
            )
        if self.status != "accepted":
            if (
                self.associated is not None
                or self.contribution is not None
                or self.supporting_count
            ):
                raise ValueError(
                    "declined association cannot contain a selected contribution"
                )
            return self
        contribution = self.contribution
        if (
            self.associated is None
            or contribution is None
            or not 0 < self.supporting_count <= len(self.evidence)
            or not any(
                ref.event_id == contribution.annotation_event_id
                and ref.proposal_event_id == contribution.event_id
                and ref.sequence == contribution.sequence
                and ref.whole_digest == contribution.whole_digest
                for ref in self.evidence
            )
        ):
            raise ValueError(
                "accepted association requires a referenced supporting occurrence"
            )
        return self


class LegacyAssociationEvidence(BaseModel):
    """Exact persisted evidence shape from the initial enrichment format."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    experience: Experience
    sequence: int = Field(gt=0)
    whole_digest: str


class LegacyAssociationResult(BaseModel):
    """Replay an already prepared result without changing its original bytes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: AssociationStatus
    cues: tuple[GraphBindingRef, ...]
    associated: GraphBindingRef | None = None
    evidence: tuple[LegacyAssociationEvidence, ...] = ()
    matched_count: int = Field(default=0, ge=0)
    reason: str | None = None


def recalled_event_ids(
    result: AssociationResult | LegacyAssociationResult,
) -> tuple[str, ...]:
    """Preserve the recorded occurrence order for idempotent event admission."""
    if isinstance(result, LegacyAssociationResult):
        return tuple(
            dict.fromkeys(item.experience.event_id for item in result.evidence)
        )
    return tuple(dict.fromkeys(item.event_id for item in result.evidence))


class _Decline(Exception):
    """A deliberate refusal to select an association from the observed evidence."""

    def __init__(self, status: AssociationStatus, reason: str) -> None:
        self.status = status
        self.reason = reason
        super().__init__(reason)


def _distinct(references: tuple[GraphBindingRef, ...]) -> None:
    for key in ("binding_id", "node_uuid", "vector_digest"):
        if len({getattr(ref, key) for ref in references}) != len(references):
            raise _Decline("invalid", "duplicate or colliding graph bindings")


def _verify_binding(binding: GraphBinding, ref: GraphBindingRef) -> None:
    cue = binding.cue
    if (
        binding.reference != ref
        or cue.shape != (WIDTH,)
        or cue.dtype != torch.complex64
        or not torch.isfinite(cue).all()
        or not cue.abs().any()
        or content_digest(cue) != ref.vector_digest
    ):
        raise _Decline("invalid", "graph binding disagrees with its recorded vector")


def _evidence_reference(match: DecodedExperience) -> AssociationEvidence:
    content = match.experience.content
    proposal_id = (
        content.get("proposal_event_id") if isinstance(content, dict) else None
    )
    return AssociationEvidence(
        event_id=match.experience.event_id,
        proposal_event_id=(
            proposal_id if isinstance(proposal_id, str) and proposal_id else None
        ),
        sequence=match.receipt.sequence,
        whole_digest=match.receipt.whole_digest,
        material_members_digest=match.receipt.material_members_digest,
        cue_members_digest=match.receipt.cue_members_digest,
    )


def _proposal_evidence(
    experience: Experience,
    sequence: int,
    whole_digest: str,
    annotation: GraphAnnotation,
) -> AssociationContribution:
    """Recover the original proposal's provenance from decoded material."""
    proposal = annotation.proposal
    source = proposal.get("source_service")
    metadata = proposal.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    origin = metadata.get("experience_delivery")
    if (
        proposal.get("proposal_id") != annotation.proposal_event_id
        or annotation.proposal_event_id not in experience.related_event_ids
        or not isinstance(source, str)
        or not source
    ):
        raise _Decline(
            "invalid", "recalled proposal provenance disagrees with its annotation"
        )
    if "experience_delivery" in metadata:
        if not isinstance(origin, dict):
            raise _Decline("invalid", "recalled proposal has invalid delivery origin")
        role = origin.get("role")
        occurred_at = origin.get("occurred_at")
        if (
            origin.get("event_id") != annotation.proposal_event_id
            or origin.get("conversation_id") != experience.conversation_id
            or origin.get("request_id") != experience.request_id
            or role not in ("user", "assistant")
        ):
            raise _Decline(
                "invalid", "recalled proposal origin disagrees with its annotation"
            )
    else:
        # The legacy delivery path preserves the explicit role when supplied.
        role = metadata.get("role")
        role = role if role in ("user", "assistant") else "proposal"
        occurred_at = proposal.get("generated_at")
    text = proposal.get("raw_text")
    if (
        not isinstance(role, str)
        or not isinstance(occurred_at, str)
        or (text is not None and not isinstance(text, str))
    ):
        raise _Decline("invalid", "recalled proposal has invalid text or timestamp")
    return AssociationContribution(
        event_id=annotation.proposal_event_id,
        annotation_event_id=experience.event_id,
        sequence=sequence,
        whole_digest=whole_digest,
        occurred_at=occurred_at,
        source=source,
        role=role,
        text=text,
        mentions=tuple(
            AssociationMention(
                node_uuid=ref.node_uuid, name=ref.name, type=ref.node_type
            )
            for ref in annotation.bindings
        ),
    )


class AssociationQuery:
    """Consult continuing memory once, then qualify its actual recalled members."""

    def __init__(
        self, memory: ExperienceCoordinator, registry: GraphBindingRegistry
    ) -> None:
        self._memory = memory
        self._registry = registry

    def query(
        self,
        bindings: tuple[GraphBinding, ...],
        *,
        bindings_complete: bool,
        conversation_id: str,
        request_id: str,
        before_sequence: int,
        inspection: Callable[[AssociationQueryInspection], None] | None = None,
    ) -> AssociationResult:
        started = perf_counter()
        inspected: dict[str, int | float | None] = {}
        cues = tuple(binding.reference for binding in bindings)
        evidence: tuple[AssociationEvidence, ...] = ()
        matched_count = 0
        associated = None
        contribution = None
        supporting_count = 0
        reason = None
        status: AssociationStatus
        current: dict[GraphBindingRef, GraphBinding | None] = {}
        historical: dict[GraphBindingRef, GraphBinding] = {}
        try:
            if not bindings_complete:
                raise _Decline("unavailable", "current graph bindings are incomplete")
            if not bindings:
                raise _Decline("no_cue", "no resolved graph cues")
            _distinct(cues)
            for cue_binding in bindings:
                _verify_binding(cue_binding, cue_binding.reference)
                live = self._registry.resolve(cue_binding.reference)
                current[cue_binding.reference] = live
                if live is None:
                    raise _Decline("unavailable", "a current graph cue is unavailable")
                _verify_binding(live, cue_binding.reference)
                if not byte_equal(live.cue, cue_binding.cue):
                    raise _Decline(
                        "invalid", "query cue differs from the current binding"
                    )

            # No journal or graph candidate list is supplied to this operation.
            # ContinuingMemory uses the generic exact-threshold Cliste recall.
            matches = self._memory.recall(
                torch.stack([binding.cue for binding in bindings])
            )
            matched_count = len(matches)
            earlier_count = same_conversation_count = distinct_request_count = 0
            applicable = []
            for match in matches:
                if match.receipt.sequence >= before_sequence:
                    continue
                earlier_count += 1
                if match.experience.conversation_id != conversation_id:
                    continue
                same_conversation_count += 1
                if match.experience.request_id == request_id:
                    continue
                distinct_request_count += 1
                if match.experience.role == "graph_bound_annotation":
                    applicable.append(match)
            inspected.update(
                matched_count=len(matches),
                earlier_count=earlier_count,
                same_conversation_count=same_conversation_count,
                distinct_request_count=distinct_request_count,
                eligible_count=len(applicable),
            )
            evidence = tuple(_evidence_reference(match) for match in applicable)

            additional: set[GraphBindingRef] = set()
            required = {binding.reference: binding.cue for binding in bindings}
            earliest: AssociationContribution | None = None
            supporting = 0
            for match, observed in zip(applicable, evidence, strict=True):
                extras, candidate = self._additional_bindings(
                    match, observed, required, historical, current
                )
                additional.update(extras)
                if extras:
                    supporting += 1
                    if earliest is None or candidate.sequence < earliest.sequence:
                        earliest = candidate

            inspected["distinct_extra_count"] = len(additional)
            if not additional:
                raise _Decline(
                    "miss",
                    "no additional grounded member in prior matching experiences",
                )
            if len(additional) != 1:
                raise _Decline(
                    "ambiguous",
                    "matching experiences supply conflicting additional members",
                )
            associated = next(iter(additional))
            # Chronology selects a supporting example only after the full set
            # of matching occurrences establishes one unambiguous extra.
            contribution = earliest
            supporting_count = supporting
            status = "accepted"
        except _Decline as declined:
            status, reason = declined.status, declined.reason
        except (GraphBindingIntegrityError, ValueError):
            status, reason = (
                "invalid",
                "recalled material or graph binding failed validation",
            )
        except Exception as error:
            status, reason = (
                "unavailable",
                f"associative query failed ({type(error).__name__})",
            )

        result = AssociationResult(
            status=status,
            cues=cues,
            associated=associated,
            evidence=evidence,
            matched_count=matched_count,
            supporting_count=supporting_count,
            contribution=contribution,
            reason=reason,
        )
        if inspection is not None:
            inspection(
                AssociationQueryInspection.model_validate(
                    {
                        "before_sequence": before_sequence,
                        "duration_ms": (perf_counter() - started) * 1000,
                        **inspected,
                    }
                )
            )
        return result

    def _additional_bindings(
        self,
        match: DecodedExperience,
        evidence: AssociationEvidence,
        required: dict[GraphBindingRef, torch.Tensor],
        historical: dict[GraphBindingRef, GraphBinding],
        current: dict[GraphBindingRef, GraphBinding | None],
    ) -> tuple[set[GraphBindingRef], AssociationContribution]:
        experience = match.experience
        if (
            experience.kind != ExperienceKind.PROCESSING_RESULT
            or experience.source != "sophia"
        ):
            raise _Decline(
                "invalid", "recalled graph annotation has invalid provenance"
            )
        annotation = GraphAnnotation.model_validate(experience.content)
        candidate = _proposal_evidence(
            experience, evidence.sequence, evidence.whole_digest, annotation
        )
        _distinct(annotation.bindings)
        if match.cues.shape != (len(annotation.bindings), WIDTH):
            raise _Decline(
                "invalid", "decoded graph bindings do not match retained member count"
            )
        for ref, member in zip(annotation.bindings, match.cues, strict=True):
            if ref not in historical:
                historical[ref] = self._registry.read(ref)
                _verify_binding(historical[ref], ref)
            if not byte_equal(historical[ref].cue, member):
                raise _Decline(
                    "invalid",
                    "decoded graph binding is missing its exact retained member",
                )
            if ref in required and not byte_equal(required[ref], member):
                raise _Decline(
                    "invalid", "retained member differs from the exact query cue"
                )
        if not set(required).issubset(annotation.bindings):
            raise _Decline(
                "invalid", "a recalled annotation lacks the required exact graph cues"
            )
        if not annotation.bindings_complete:
            raise _Decline(
                "ambiguous", "a matching experience has unresolved graph bindings"
            )
        additional = set(annotation.bindings).difference(required)
        for ref, member in zip(annotation.bindings, match.cues, strict=True):
            if ref not in additional:
                continue
            if ref not in current:
                current[ref] = self._registry.resolve(ref)
            live = current[ref]
            if live is None:
                raise _Decline(
                    "ambiguous", "an additional graph binding is no longer grounded"
                )
            _verify_binding(live, ref)
            if not byte_equal(live.cue, member):
                raise _Decline(
                    "invalid", "current graph binding differs from the retained member"
                )
        return additional, candidate


def context_item(
    result: AssociationResult | LegacyAssociationResult,
) -> dict[str, JsonValue] | None:
    """Return a provenance-bearing context addition only for an accepted result."""
    associated = result.associated
    if result.status != "accepted" or associated is None:
        return None
    supporting: list[JsonValue] = []
    association: dict[str, JsonValue] = {
        "relation": "shared_mention",
        "cue_names": [ref.name for ref in result.cues],
        "evidence_status": "unverified",
    }
    if isinstance(result, LegacyAssociationResult):
        for evidence in result.evidence:
            annotation = GraphAnnotation.model_validate(evidence.experience.content)
            if associated in annotation.bindings:
                supporting.append(
                    _proposal_evidence(
                        evidence.experience,
                        evidence.sequence,
                        evidence.whole_digest,
                        annotation,
                    ).model_dump(mode="json")
                )
    else:
        if result.contribution is None:
            return None
        association["supporting_count"] = result.supporting_count
        supporting.append(result.contribution.model_dump(mode="json"))
    association["evidence"] = supporting
    return {
        "kind": "association",
        "node_uuid": associated.node_uuid,
        "name": associated.name,
        "type": associated.node_type,
        "representation": associated.representation,
        "association": association,
    }
