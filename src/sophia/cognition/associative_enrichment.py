"""Select one additional grounded mention from recalled experiences."""

from __future__ import annotations

from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict, Field, JsonValue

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


class GraphAnnotation(BaseModel):
    """Retain actual proposal material, graph outcome and its independent cue order."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    proposal_event_id: str = Field(min_length=1)
    proposal: dict[str, JsonValue]
    graph_result: dict[str, JsonValue]
    bindings: tuple[GraphBindingRef, ...]
    bindings_complete: bool


class AssociationEvidence(BaseModel):
    """An occurrence actually decoded from the recalled whole's members."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    experience: Experience
    sequence: int = Field(gt=0)
    whole_digest: str


class AssociationResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    status: AssociationStatus
    cues: tuple[GraphBindingRef, ...]
    associated: GraphBindingRef | None = None
    evidence: tuple[AssociationEvidence, ...] = ()
    matched_count: int = Field(default=0, ge=0)
    reason: str | None = None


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


def _proposal_evidence(
    evidence: AssociationEvidence, annotation: GraphAnnotation
) -> dict[str, JsonValue]:
    """Recover the original proposal's provenance from decoded material."""
    experience = evidence.experience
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
    if not isinstance(occurred_at, str) or (
        text is not None and not isinstance(text, str)
    ):
        raise _Decline("invalid", "recalled proposal has invalid text or timestamp")
    return {
        "event_id": annotation.proposal_event_id,
        "annotation_event_id": experience.event_id,
        "sequence": evidence.sequence,
        "whole_digest": evidence.whole_digest,
        "occurred_at": occurred_at,
        "source": source,
        "role": role,
        "text": text,
        "mentions": [
            {"node_uuid": ref.node_uuid, "name": ref.name, "type": ref.node_type}
            for ref in annotation.bindings
        ],
    }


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
    ) -> AssociationResult:
        cues = tuple(binding.reference for binding in bindings)
        evidence: tuple[AssociationEvidence, ...] = ()
        matched_count = 0
        associated = None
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
            applicable = tuple(
                match
                for match in matches
                if match.receipt.sequence < before_sequence
                and match.experience.conversation_id == conversation_id
                and match.experience.request_id != request_id
                and match.experience.role == "graph_bound_annotation"
            )
            evidence = tuple(
                AssociationEvidence(
                    experience=match.experience,
                    sequence=match.receipt.sequence,
                    whole_digest=match.receipt.whole_digest,
                )
                for match in applicable
            )

            additional: set[GraphBindingRef] = set()
            required = {binding.reference: binding.cue for binding in bindings}
            for match, observed in zip(applicable, evidence, strict=True):
                additional.update(
                    self._additional_bindings(
                        match, observed, required, historical, current
                    )
                )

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

        return AssociationResult(
            status=status,
            cues=cues,
            associated=associated,
            evidence=evidence,
            matched_count=matched_count,
            reason=reason,
        )

    def _additional_bindings(
        self,
        match: DecodedExperience,
        evidence: AssociationEvidence,
        required: dict[GraphBindingRef, torch.Tensor],
        historical: dict[GraphBindingRef, GraphBinding],
        current: dict[GraphBindingRef, GraphBinding | None],
    ) -> set[GraphBindingRef]:
        experience = match.experience
        if (
            experience.kind != ExperienceKind.PROCESSING_RESULT
            or experience.source != "sophia"
        ):
            raise _Decline(
                "invalid", "recalled graph annotation has invalid provenance"
            )
        annotation = GraphAnnotation.model_validate(experience.content)
        _proposal_evidence(evidence, annotation)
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
        return additional


def context_item(result: AssociationResult) -> dict[str, JsonValue] | None:
    """Return a provenance-bearing context addition only for an accepted result."""
    associated = result.associated
    if result.status != "accepted" or associated is None:
        return None
    supporting: list[JsonValue] = []
    for evidence in result.evidence:
        annotation = GraphAnnotation.model_validate(evidence.experience.content)
        if associated in annotation.bindings:
            supporting.append(_proposal_evidence(evidence, annotation))
    return {
        "kind": "association",
        "node_uuid": associated.node_uuid,
        "name": associated.name,
        "type": associated.node_type,
        "representation": associated.representation,
        "association": {
            "relation": "shared_mention",
            "cue_names": [ref.name for ref in result.cues],
            "evidence_status": "unverified",
            "evidence": supporting,
        },
    }
