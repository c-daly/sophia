"""Qualify the conversion from an actual associative result to a scoped claim."""

from datetime import UTC, datetime

import pytest
from logos_events.language import AbstainAct, DeferAct, InformAct, OccurrenceEvidence

from sophia.cognition.associative_enrichment import (
    AssociationContribution,
    AssociationEvidence,
    AssociationMention,
    AssociationQuery,
    AssociationQueryInspection,
    AssociationResult,
    GraphAnnotation,
    LegacyAssociationResult,
)
from sophia.cognition.continuing_memory import ContinuingMemory
from sophia.cognition.graph_bindings import GraphBindingRef
from sophia.cognition.shared_mention_selection import select_shared_mention
from sophia.ingestion.association_store import (
    AssociationDeliveryPlan,
    LegacyAssociationDeliveryPlan,
)
from test_associative_enrichment import RegistryDouble, admit
from test_continuing_memory import JournalDouble, coordinator

pytestmark = pytest.mark.unit

NOW = datetime(2026, 12, 23, tzinfo=UTC)
LIFE = "test-life"


def binding(node_id, label):
    return GraphBindingRef(
        binding_id=f"binding-{node_id}",
        node_uuid=node_id,
        name=label,
        node_type="Entity",
        meaning_digest=f"meaning-{node_id}",
        representation="opaque",
        vector_digest=f"vector-{node_id}",
        established_event_id=f"origin-{node_id}",
    )


def plan_for(result, *, complete=True, before=20):
    return AssociationDeliveryPlan(
        input_digest="input",
        prepared_at=NOW,
        annotation=GraphAnnotation(
            proposal_event_id="current-proposal",
            proposal={},
            graph_result={},
            bindings=result.cues,
            bindings_complete=complete,
        ),
        result=result,
        inspection=AssociationQueryInspection(before_sequence=before),
    )


@pytest.fixture
def accepted():
    # Identical labels do not establish graph identity.
    a, b, extra = (
        binding("node-a", "Shared spelling"),
        binding("node-b", "Second"),
        binding("node-x", "Shared spelling"),
    )
    support = AssociationEvidence(
        event_id="prior-annotation",
        proposal_event_id="earlier-proposal",
        sequence=7,
        whole_digest="1" * 64,
        material_members_digest="2" * 64,
        cue_members_digest="3" * 64,
    )
    unrelated_evidence = AssociationEvidence(
        event_id="cue-only-annotation",
        proposal_event_id="cue-only-proposal",
        sequence=2,
        whole_digest="4" * 64,
        material_members_digest="5" * 64,
        cue_members_digest="6" * 64,
    )
    contribution = AssociationContribution(
        event_id="earlier-proposal",
        annotation_event_id="prior-annotation",
        sequence=7,
        whole_digest=support.whole_digest,
        occurred_at=NOW.isoformat(),
        source="hermes",
        role="assistant",
        text="The original source text need not express any particular relation.",
        mentions=tuple(
            AssociationMention(
                node_uuid=binding.node_uuid, name=binding.name, type=binding.node_type
            )
            for binding in (a, b, extra)
        ),
    )
    return plan_for(
        AssociationResult(
            status="accepted",
            cues=(a, b),
            associated=extra,
            evidence=(unrelated_evidence, support),
            matched_count=2,
            supporting_count=1,
            contribution=contribution,
        )
    )


def select(cues, plan, *, context_valid=True):
    return select_shared_mention(cues, plan, context_valid=context_valid, life_id=LIFE)


def test_claims_follow_explicit_cue_order_and_exact_support(accepted):
    outcome = select(("node-b", "node-a"), accepted)
    assert isinstance(outcome.act, InformAct)
    assert tuple(claim.subject.ref for claim in outcome.act.claims) == (
        "node-b",
        "node-a",
    )
    exact = accepted.result.evidence[1]
    assert outcome.evidence == (
        OccurrenceEvidence(
            ref="shared-mention-support",
            life_id=LIFE,
            event_id=exact.event_id,
            sequence=exact.sequence,
            whole_digest=exact.whole_digest,
            material_members_digest=exact.material_members_digest,
        ),
    )
    for claim in outcome.act.claims:
        assert claim.object.ref == "node-x"
        assert claim.object.label == "Shared spelling"
        assert claim.scope == "shared_mention"
        assert claim.predicate.ref == "shared_mention"
        assert claim.predicate.label == "shared mention"
        assert claim.support_refs == (outcome.evidence[0].ref,)
        assert claim.attribution == (
            "hermes (assistant) proposal earlier-proposal, "
            "earlier annotation prior-annotation (occurrence 7)"
        )
        assert claim.valid_from is None and claim.valid_until is None


@pytest.mark.parametrize(
    "cues",
    [
        ("node-a", "node-a"),
        ("node-a",),
        ("node-a", "node-b", "node-x"),
        ("node-x", "node-b"),
        (),
    ],
)
def test_unrelated_or_duplicate_cues_do_not_select(accepted, cues):
    outcome = select(cues, accepted)
    assert isinstance(outcome.act, DeferAct)
    assert not outcome.evidence


def test_binding_revalidation_failure_defers(accepted):
    outcome = select(("node-a", "node-b"), accepted, context_valid=False)
    assert isinstance(outcome.act, DeferAct)
    assert not outcome.evidence


@pytest.mark.parametrize(
    ("status", "expected_type", "reason"),
    [
        ("miss", AbstainAct, "insufficient_evidence"),
        ("ambiguous", AbstainAct, "ambiguous_reference"),
        ("invalid", DeferAct, None),
        ("unavailable", DeferAct, None),
    ],
)
def test_completed_declines_and_unavailable_results_remain_distinct(
    accepted, status, expected_type, reason
):
    result = AssociationResult(status=status, cues=accepted.result.cues)
    outcome = select(("node-a", "node-b"), plan_for(result), context_valid=False)
    assert isinstance(outcome.act, expected_type)
    if reason is not None:
        assert outcome.act.reason == reason
    assert not outcome.evidence


def test_no_cue_is_insufficient_only_if_the_intent_has_no_grounded_cues():
    plan = plan_for(AssociationResult(status="no_cue", cues=()))
    empty = select((), plan, context_valid=False)
    assert empty.act == AbstainAct(reason="insufficient_evidence")
    assert isinstance(
        select(("requested-node",), plan, context_valid=False).act,
        DeferAct,
    )


def test_missing_and_legacy_plans_defer(accepted):
    legacy = LegacyAssociationDeliveryPlan(
        input_digest=accepted.input_digest,
        prepared_at=accepted.prepared_at,
        annotation=accepted.annotation,
        result=LegacyAssociationResult(status="miss", cues=accepted.result.cues),
    )
    for plan in (None, legacy):
        outcome = select(("node-a", "node-b"), plan, context_valid=False)
        assert isinstance(outcome.act, DeferAct)
        assert not outcome.evidence


@pytest.mark.parametrize("damage", ["mention", "conflicting_receipt", "newer", "self"])
def test_inconsistent_provenance_is_rejected(accepted, damage):
    result = accepted.result
    contribution = result.contribution
    assert contribution is not None
    if damage == "mention":
        mentions = list(contribution.mentions)
        mentions[-1] = mentions[-1].model_copy(update={"node_uuid": "unrelated-node"})
        result = result.model_copy(
            update={
                "contribution": contribution.model_copy(
                    update={"mentions": tuple(mentions)}
                )
            }
        )
    elif damage == "conflicting_receipt":
        extra = result.evidence[1].model_copy(
            update={"material_members_digest": "a" * 64}
        )
        result = result.model_copy(
            update={"evidence": (*result.evidence, extra), "matched_count": 3}
        )
    elif damage == "self":
        support = result.evidence[1].model_copy(
            update={"proposal_event_id": "current-proposal"}
        )
        result = result.model_copy(
            update={
                "contribution": contribution.model_copy(
                    update={"event_id": "current-proposal"}
                ),
                "evidence": (result.evidence[0], support),
            }
        )
    plan = plan_for(result, before=contribution.sequence if damage == "newer" else 20)
    outcome = select(("node-a", "node-b"), plan)
    assert isinstance(outcome.act, DeferAct)
    assert not outcome.evidence


def test_inconsistent_plan_or_incomplete_binding_cannot_select(accepted):
    mismatched = accepted.model_copy(
        update={"annotation": accepted.annotation.model_copy(update={"bindings": ()})}
    )
    miss = AssociationResult(status="miss", cues=accepted.result.cues)
    for plan in (mismatched, plan_for(miss, complete=False)):
        outcome = select(("node-a", "node-b"), plan)
        assert isinstance(outcome.act, DeferAct)
        assert not outcome.evidence


def test_exact_receipt_is_taken_from_actual_cliste_recall():
    registry = RegistryDouble()
    a, b, x, y = (registry.add(name, seed) for seed, name in enumerate("ABXY"))
    memory = ContinuingMemory(JournalDouble(), LIFE)
    try:
        service = coordinator(memory)
        support = admit(service, "past", (a, b, x), role="user")
        admit(service, "cue-only", (a, b))
        admit(service, "other-conversation", (a, b, y), conversation="elsewhere")
        before = memory.sequence + 1
        result = AssociationQuery(service, registry).query(
            (a, b),
            bindings_complete=True,
            conversation_id="chat",
            request_id="current",
            before_sequence=before,
        )
        assert result.status == "accepted"
        outcome = select(
            (a.reference.node_uuid, b.reference.node_uuid),
            plan_for(result, before=before),
        )
        assert isinstance(outcome.act, InformAct)
        assert {claim.object.ref for claim in outcome.act.claims} == {
            x.reference.node_uuid
        }
        evidence = outcome.evidence[0]
        assert evidence.event_id == support.event_id
        assert evidence.sequence == support.sequence
        assert evidence.whole_digest == support.whole_digest
        assert evidence.material_members_digest == support.material_members_digest
        assert (
            "hermes (user) proposal proposal-past" in outcome.act.claims[0].attribution
        )
    finally:
        memory.close()


def test_multiple_claims_keep_their_own_support_without_cross_links():
    registry = RegistryDouble()
    a, x, y, z = (registry.add(name, seed) for seed, name in enumerate("AXYZ"))
    memory = ContinuingMemory(JournalDouble(), LIFE)
    try:
        service = coordinator(memory)
        admit(service, "first", (a, x, y))
        admit(service, "second", (a, y, z))
        result = AssociationQuery(service, registry).query(
            (a,),
            bindings_complete=True,
            conversation_id="chat",
            request_id="now",
            before_sequence=memory.sequence + 1,
        )
        saved = AssociationDeliveryPlan.model_validate_json(
            plan_for(result).model_dump_json()
        )
        selected = select((a.reference.node_uuid,), saved)
        assert isinstance(selected.act, InformAct)
        sources = {item.ref: item.event_id for item in selected.evidence}
        assert len(sources) == 2
        assert [
            (c.subject.label, c.object.label, sources[c.support_refs[0]])
            for c in selected.act.claims
        ] == [("A", "X", "first"), ("A", "Y", "first"), ("A", "Z", "second")]
        assert all(c.scope == "shared_mention" for c in selected.act.claims)
        assert isinstance(
            select((a.reference.node_uuid,), saved, context_valid=False).act, DeferAct
        )
        damaged = result.model_dump(mode="json")
        damaged["groups"][0]["contribution"]["mentions"].pop()
        with pytest.raises(ValueError, match="shared mentions"):
            AssociationResult.model_validate(damaged)
    finally:
        memory.close()
