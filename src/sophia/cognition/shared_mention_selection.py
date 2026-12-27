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

    associated = result.associated
    contribution = result.contribution
    if not context_valid:
        return _defer("the shared-mention context is no longer grounded")
    if (
        associated is None
        or contribution is None
        or not cue_node_ids
        or associated.node_uuid in cues_by_id
    ):
        return _defer("the selected associative material is incomplete")

    matching = [
        evidence
        for evidence in result.evidence
        if evidence.event_id == contribution.annotation_event_id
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
        return _defer("the supporting occurrence does not match the earlier result")

    expected_mentions = {
        (ref.node_uuid, ref.name, ref.node_type) for ref in (*result.cues, associated)
    }
    observed_mentions = {
        (mention.node_uuid, mention.name, mention.type)
        for mention in contribution.mentions
    }
    if observed_mentions != expected_mentions or len(contribution.mentions) != len(
        expected_mentions
    ):
        return _defer(
            "the supporting occurrence does not contain the selected mentions"
        )

    attribution = (
        f"{contribution.source} ({contribution.role}) proposal {contribution.event_id}, "
        f"earlier annotation {contribution.annotation_event_id} "
        f"(occurrence {contribution.sequence})"
    )
    try:
        evidence = OccurrenceEvidence(
            ref="shared-mention-support",
            life_id=life_id,
            event_id=support.event_id,
            sequence=support.sequence,
            whole_digest=support.whole_digest,
            material_members_digest=support.material_members_digest,
        )
        predicate = EntityTerm(ref="shared_mention", label="shared mention")
        target = EntityTerm(ref=associated.node_uuid, label=associated.name)
        claims = tuple(
            DirectedClaim(
                claim_id=f"shared-mention-{index}",
                subject=EntityTerm(
                    ref=node_id,
                    label=cues_by_id[node_id].name,
                ),
                predicate=predicate,
                object=target,
                scope="shared_mention",
                attribution=attribution,
                support_refs=(evidence.ref,),
            )
            for index, node_id in enumerate(cue_node_ids)
        )
        return SharedMentionSelection(InformAct(claims=claims), (evidence,))
    except ValidationError:
        return _defer(
            "the selected material cannot be represented by the language contract"
        )
