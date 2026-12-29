"""Select a communicative claim from Sophia's retained associative result."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from logos_events.language import (
    AbstainAct,
    DeferAct,
    DirectedClaim,
    EntityTerm,
    InformAct,
    OccurrenceEvidence,
)
from pydantic import ValidationError

from sophia.cognition.associative_enrichment import SharedMentions

if TYPE_CHECKING:
    from sophia.ingestion.association_store import StoredAssociationPlan


@dataclass(frozen=True)
class SharedMentionSelection:
    act: InformAct | AbstainAct | DeferAct
    evidence: tuple[OccurrenceEvidence, ...] = ()


def _defer(reason: str) -> SharedMentionSelection:
    return SharedMentionSelection(DeferAct(reason=reason))


def select_shared_mention(
    cue_node_ids: tuple[str, ...],
    plan: StoredAssociationPlan | None,
    *,
    context_valid: bool,
    life_id: str,
) -> SharedMentionSelection:
    """Use the existing association result for the exact intended graph cues.

    The plan was prepared before the current graph-bound occurrence was
    admitted. Its context must have survived the binding checks performed on
    commit. Only the earlier occurrence returned by the associative mechanism
    can support the selected shared-mention claims.
    """
    if len(set(cue_node_ids)) != len(cue_node_ids) or len(cue_node_ids) > 16:
        return _defer("the requested shared-mention cues are invalid")
    if plan is None or plan.version != 2:
        return _defer("the current associative result is unavailable")

    result = plan.result
    cues_by_id = {cue.node_uuid: cue for cue in result.cues}
    if (
        len(cues_by_id) != len(result.cues)
        or set(cues_by_id) != set(cue_node_ids)
        or plan.annotation.bindings != result.cues
    ):
        return _defer("the associative result does not match the requested cues")
    if not plan.annotation.bindings_complete or result.status in (
        "invalid",
        "unavailable",
    ):
        return _defer("the associative evidence could not be established")
    if result.status == "ambiguous":
        return SharedMentionSelection(AbstainAct(reason="ambiguous_reference"))
    if result.status in ("miss", "no_cue"):
        return SharedMentionSelection(AbstainAct(reason="insufficient_evidence"))

    if not context_valid:
        return _defer("the shared-mention context is no longer grounded")
    groups = result.groups
    if result.associated is not None and result.contribution is not None:
        groups = (
            SharedMentions(
                members=(result.associated,), contribution=result.contribution
            ),
        )
    if not cue_node_ids or not groups:
        return _defer("the selected associative material is incomplete")

    # Each occurrence supports only its own cue-to-member pairs. Never infer
    # links between the extras from different experiences.
    expected = {
        (ref.node_uuid, ref.name, ref.node_type)
        for ref in (
            *result.cues,
            *(member for group in groups for member in group.members),
        )
    }
    if len({node for node, _, _ in expected}) != len(result.cues) + sum(
        len(g.members) for g in groups
    ):
        return _defer("the selected mentions overlap")
    if len(cue_node_ids) * sum(len(g.members) for g in groups) > 16:
        return _defer("the requested mentions exceed the claim limit")
    claims: list[DirectedClaim] = []
    evidence: list[OccurrenceEvidence] = []
    predicate = EntityTerm(ref="shared_mention", label="shared mention")
    try:
        for group in groups:
            contribution = group.contribution
            matching = [
                ref
                for ref in result.evidence
                if ref.event_id == contribution.annotation_event_id
            ]
            if len(matching) != 1:
                return _defer("the supporting occurrence is ambiguous or unavailable")
            support = matching[0]
            if (
                support.proposal_event_id != contribution.event_id
                or support.sequence != contribution.sequence
                or support.whole_digest != contribution.whole_digest
                or contribution.event_id == plan.annotation.proposal_event_id
                or (
                    plan.inspection is not None
                    and support.sequence >= plan.inspection.before_sequence
                )
            ):
                return _defer(
                    "the supporting occurrence does not match the earlier result"
                )
            required = {
                (r.node_uuid, r.name, r.node_type)
                for r in (*result.cues, *group.members)
            }
            observed = {(m.node_uuid, m.name, m.type) for m in contribution.mentions}
            if (
                len(observed) != len(contribution.mentions)
                or not required <= observed <= expected
            ):
                return _defer(
                    "the supporting occurrence does not contain the selected mentions"
                )

            ref = (
                "shared-mention-support"
                if not evidence
                else f"shared-mention-support-{len(evidence)}"
            )
            evidence.append(
                OccurrenceEvidence(
                    ref=ref,
                    life_id=life_id,
                    event_id=support.event_id,
                    sequence=support.sequence,
                    whole_digest=support.whole_digest,
                    material_members_digest=support.material_members_digest,
                )
            )
            attribution = (
                f"{contribution.source} ({contribution.role}) proposal {contribution.event_id}, "
                f"earlier annotation {contribution.annotation_event_id} "
                f"(occurrence {contribution.sequence})"
            )
            for member in group.members:
                target = EntityTerm(ref=member.node_uuid, label=member.name)
                for node_id in cue_node_ids:
                    claims.append(
                        DirectedClaim(
                            claim_id=f"shared-mention-{len(claims)}",
                            subject=EntityTerm(
                                ref=node_id, label=cues_by_id[node_id].name
                            ),
                            predicate=predicate,
                            object=target,
                            scope="shared_mention",
                            attribution=attribution,
                            support_refs=(ref,),
                        )
                    )
        return SharedMentionSelection(InformAct(claims=tuple(claims)), tuple(evidence))
    except ValidationError:
        return _defer(
            "the selected material cannot be represented by the language contract"
        )
