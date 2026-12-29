"""Qualify grounded mentions against their original recalled experiences."""

from __future__ import annotations

from collections.abc import Callable
from time import perf_counter
from typing import Any, Literal

import torch
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from sophia.cognition.continuing_memory import ASSOCIATION_RECALL_MINIMUM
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
    "accepted", "multiple", "no_cue", "miss", "ambiguous", "invalid", "unavailable"
]

AssociationCandidateDisposition = Literal[
    "excluded_sequence",
    "excluded_conversation",
    "excluded_request",
    "excluded_role",
    "excluded_binding",
    "not_assessed",
    "eligible_no_extra",
    "eligible_supporting",
    "selected_contribution",
    "invalid",
    "ambiguous",
    "unavailable",
]
MAX_INSPECTED_CANDIDATES = 64
MAX_INSPECTED_EXTRAS = 16


class AssociationCandidateInspection(BaseModel):
    """One decoded occurrence returned by the actual recall call."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str
    proposal_event_id: str | None = None
    sequence: int = Field(gt=0)
    whole_digest: str
    material_members_digest: str
    cue_members_digest: str
    conversation_id: str
    request_id: str
    source: str
    role: str
    disposition: AssociationCandidateDisposition
    reason: str | None = None
    extras: tuple[GraphBindingRef, ...] = ()
    extras_omitted_count: int = Field(default=0, ge=0)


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
    candidates: tuple[AssociationCandidateInspection, ...] | None = None
    candidates_omitted_count: int | None = Field(default=None, ge=0)
    recall_minimum: float | None = None
    score_availability: Literal["unavailable"] | None = None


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


class SharedMentions(BaseModel):
    """New members first encountered together in one supporting occurrence."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    members: tuple[GraphBindingRef, ...] = Field(min_length=1)
    contribution: AssociationContribution


class AssociationResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    status: AssociationStatus
    cues: tuple[GraphBindingRef, ...]
    associated: GraphBindingRef | None = None
    evidence: tuple[AssociationEvidence, ...] = ()
    matched_count: int = Field(default=0, ge=0)
    supporting_count: int = Field(default=0, ge=0)
    contribution: AssociationContribution | None = None
    groups: tuple[SharedMentions, ...] = ()
    reason: str | None = None

    @model_serializer(mode="wrap")
    def serialize_result(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        """Preserve the exact representation of already journaled queries on replay."""
        result: dict[str, Any] = handler(self)
        if not self.groups:
            result.pop("groups", None)
        return result

    @model_validator(mode="after")
    def validate_contribution(self) -> AssociationResult:
        if self.matched_count < len(self.evidence):
            raise ValueError(
                "eligible evidence exceeds the number of recalled occurrences"
            )
        if self.status == "multiple":
            self._validate_groups()
            return self
        if self.groups:
            raise ValueError("only multiple mentions can have grouped evidence")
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

    def _validate_groups(self) -> None:
        if (
            self.associated is not None
            or self.contribution is not None
            or self.supporting_count
        ):
            raise ValueError("multiple mentions cannot identify a single winner")
        observed = {
            (e.event_id, e.proposal_event_id, e.sequence, e.whole_digest)
            for e in self.evidence
        }
        seen = {ref.node_uuid: (ref.name, ref.node_type) for ref in self.cues}
        for group in self.groups:
            c = group.contribution
            if (
                c.annotation_event_id,
                c.event_id,
                c.sequence,
                c.whole_digest,
            ) not in observed:
                raise ValueError("unreferenced shared mention")
            for member in group.members:
                if member.node_uuid in seen:
                    raise ValueError("repeated shared mention")
                seen[member.node_uuid] = (member.name, member.node_type)
        if not self.cues or len(seen) < len(self.cues) + 2:
            raise ValueError("multiple mentions require distinct additional members")
        for group in self.groups:
            mentions = group.contribution.mentions
            found = {m.node_uuid: (m.name, m.type) for m in mentions}
            if (
                len(found) != len(mentions)
                or any(seen.get(k) != v for k, v in found.items())
                or any(
                    ref.node_uuid not in found for ref in (*self.cues, *group.members)
                )
            ):
                raise ValueError("shared mentions disagree with supporting evidence")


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
    if len({ref.binding_id for ref in references}) != len(references) or len(
        {ref.node_uuid for ref in references}
    ) != len(references):
        raise _Decline("invalid", "duplicate graph bindings")

    # Different nodes can share an exact content cue. A single vector must
    # still never stand for two different meanings in the same annotation.
    meanings: dict[str, str] = {}
    for ref in references:
        if (
            meanings.setdefault(ref.vector_digest, ref.meaning_digest)
            != ref.meaning_digest
        ):
            raise _Decline("invalid", "colliding graph bindings")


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
        inspected: dict[str, int | float | str | None] = {}
        candidates: list[AssociationCandidateInspection] | None = None
        assessing_index: int | None = None
        excluded_bindings: set[int] = set()
        cues = tuple(binding.reference for binding in bindings)
        evidence: tuple[AssociationEvidence, ...] = ()
        matched_count = 0
        associated = None
        contribution = None
        groups: tuple[SharedMentions, ...] = ()
        supporting_count = 0
        reason = None
        status: AssociationStatus
        current: dict[GraphBindingRef, GraphBinding | None] = {}
        historical: dict[GraphBindingRef, GraphBinding] = {}

        def observe(
            match: DecodedExperience,
            disposition: AssociationCandidateDisposition,
            reason: str,
        ) -> None:
            if candidates is None or len(candidates) >= MAX_INSPECTED_CANDIDATES:
                return
            experience, receipt = match.experience, match.receipt
            candidates.append(
                AssociationCandidateInspection(
                    event_id=experience.event_id,
                    sequence=receipt.sequence,
                    whole_digest=receipt.whole_digest,
                    material_members_digest=receipt.material_members_digest,
                    cue_members_digest=receipt.cue_members_digest,
                    conversation_id=experience.conversation_id,
                    request_id=experience.request_id,
                    source=experience.source,
                    role=experience.role,
                    disposition=disposition,
                    reason=reason,
                )
            )

        def update_candidate(index: int | None, **updates: object) -> None:
            if candidates is not None and index is not None and index < len(candidates):
                candidates[index] = candidates[index].model_copy(update=updates)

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
            inspected["recall_minimum"] = ASSOCIATION_RECALL_MINIMUM
            # The public recall result has whole identities only; the scores
            # of the selection pass are unavailable through this interface.
            inspected["score_availability"] = "unavailable"
            matches = self._memory.recall(
                torch.stack([binding.cue for binding in bindings])
            )
            matched_count = len(matches)
            if inspection is not None:
                candidates = []
            earlier_count = same_conversation_count = distinct_request_count = 0
            applicable = []
            for index, match in enumerate(matches):
                if match.receipt.sequence >= before_sequence:
                    observe(match, "excluded_sequence", "not earlier than the query")
                    continue
                earlier_count += 1
                if match.experience.conversation_id != conversation_id:
                    observe(match, "excluded_conversation", "different conversation")
                    continue
                same_conversation_count += 1
                if match.experience.request_id == request_id:
                    observe(match, "excluded_request", "same originating request")
                    continue
                distinct_request_count += 1
                if match.experience.role == "graph_bound_annotation":
                    applicable.append((index, match))
                    observe(
                        match, "not_assessed", "eligible; binding validation incomplete"
                    )
                else:
                    observe(match, "excluded_role", "not a graph-bound annotation")
            inspected.update(
                matched_count=len(matches),
                earlier_count=earlier_count,
                same_conversation_count=same_conversation_count,
                distinct_request_count=distinct_request_count,
                eligible_count=len(applicable),
            )
            evidence = tuple(_evidence_reference(match) for _, match in applicable)
            if candidates is not None:
                for (index, _), observed in zip(applicable, evidence, strict=True):
                    if index >= len(candidates):
                        break
                    update_candidate(
                        index, proposal_event_id=observed.proposal_event_id
                    )

            additional: dict[GraphBindingRef, tuple[int, AssociationContribution]] = {}
            required = {binding.reference: binding.cue for binding in bindings}
            supporting = 0
            for (index, match), observed in zip(applicable, evidence, strict=True):
                assessing_index = index
                checked = self._additional_bindings(
                    match, observed, required, historical, current
                )
                if checked is None:
                    excluded_bindings.add(index)
                    update_candidate(
                        index,
                        disposition="excluded_binding",
                        reason="same content cue belongs to a different graph node",
                    )
                    assessing_index = None
                    continue
                extras, candidate = checked
                if candidates is not None and index < len(candidates):
                    update_candidate(
                        index,
                        disposition=(
                            "eligible_supporting" if extras else "eligible_no_extra"
                        ),
                        reason=None,
                        extras=tuple(
                            sorted(extras, key=lambda ref: ref.binding_id)[
                                :MAX_INSPECTED_EXTRAS
                            ]
                        ),
                        extras_omitted_count=max(0, len(extras) - MAX_INSPECTED_EXTRAS),
                    )
                assessing_index = None
                if extras:
                    supporting += 1
                    for extra in extras:
                        prior = additional.get(extra)
                        if prior is None or candidate.sequence < prior[1].sequence:
                            additional[extra] = (index, candidate)

            inspected["distinct_extra_count"] = len(additional)
            if not additional:
                raise _Decline(
                    "miss",
                    "no additional grounded member in prior matching experiences",
                )
            if len(additional) == 1:
                associated, (index, contribution) = next(iter(additional.items()))
                supporting_count = supporting
                status = "accepted"
                update_candidate(index, disposition="selected_contribution")
            else:
                # Chronology selects provenance, never a winning answer. Keep
                # each source once even if it contributes several new names.
                by_source: dict[int, list[GraphBindingRef]] = {}
                for ref, (index, source) in additional.items():
                    by_source.setdefault(source.sequence, []).append(ref)
                    update_candidate(index, disposition="selected_contribution")
                groups = tuple(
                    SharedMentions(
                        members=tuple(sorted(members, key=lambda ref: ref.name)),
                        contribution=additional[members[0]][1],
                    )
                    for _, members in sorted(by_source.items())
                )
                status = "multiple"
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

        if assessing_index is not None:
            update_candidate(assessing_index, disposition=status, reason=reason)

        if excluded_bindings:
            evidence = tuple(
                item
                for (index, _), item in zip(applicable, evidence, strict=True)
                if index not in excluded_bindings
            )
            inspected["eligible_count"] = len(evidence)

        result = AssociationResult(
            status=status,
            cues=cues,
            associated=associated,
            evidence=evidence,
            matched_count=matched_count,
            supporting_count=supporting_count,
            contribution=contribution,
            groups=groups,
            reason=reason,
        )
        if inspection is not None:
            inspection(
                AssociationQueryInspection.model_validate(
                    {
                        "before_sequence": before_sequence,
                        "duration_ms": (perf_counter() - started) * 1000,
                        "candidates": candidates,
                        "candidates_omitted_count": (
                            matched_count - len(candidates)
                            if candidates is not None
                            else None
                        ),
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
    ) -> tuple[set[GraphBindingRef], AssociationContribution] | None:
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
        # A content hit is a candidate. The graph still requires the actual
        # reference. A verified namesake is irrelevant to this query, while
        # unexplained mismatches must still fail validation.
        missing = required.keys() - annotation.bindings
        if missing:
            for ref in missing:
                if not any(
                    other.node_uuid != ref.node_uuid
                    and other.meaning_digest == ref.meaning_digest
                    and other.vector_digest == ref.vector_digest
                    for other in annotation.bindings
                ):
                    raise _Decline(
                        "invalid",
                        "a recalled annotation lacks the required exact graph cues",
                    )
            return None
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


def context_items(
    result: AssociationResult | LegacyAssociationResult,
) -> list[dict[str, JsonValue]]:
    """Keep each mention tied to its own source, without claiming a relationship."""
    if isinstance(result, AssociationResult) and result.groups:
        return [
            _mention_item(
                ref,
                {
                    "relation": "shared_mention",
                    "cue_names": [cue.name for cue in result.cues],
                    "evidence_status": "unverified",
                    "evidence": [group.contribution.model_dump(mode="json")],
                },
            )
            for group in result.groups
            for ref in group.members
        ]
    item = context_item(result)
    return [item] if item is not None else []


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
    return _mention_item(associated, association)


def _mention_item(
    associated: GraphBindingRef, association: dict[str, JsonValue]
) -> dict[str, JsonValue]:
    return {
        "kind": "association",
        "node_uuid": associated.node_uuid,
        "name": associated.name,
        "type": associated.node_type,
        "representation": associated.representation,
        "association": association,
    }
