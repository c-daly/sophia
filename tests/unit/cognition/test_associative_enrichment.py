"""Qualify shared-mention selection against actual continuing-memory recall."""

from datetime import datetime, timezone
from unittest.mock import Mock

import pytest
import torch

from sophia.cognition import associative_enrichment
from sophia.cognition.associative_enrichment import (
    AssociationEvidence,
    AssociationQuery,
    AssociationQueryInspection,
    AssociationResult,
    GraphAnnotation,
    LegacyAssociationResult,
    context_item,
    context_items,
    recalled_event_ids,
)
from sophia.cognition.continuing_memory import (
    ASSOCIATION_RECALL_MINIMUM,
    ContinuingMemory,
)
from sophia.cognition.experience import (
    WIDTH,
    Experience,
    ExperienceKind,
    canonical_json,
)
from sophia.cognition.graph_bindings import (
    GRAPH_BINDING_REPRESENTATION,
    GraphBinding,
    GraphBindingIntegrityError,
    GraphBindingRef,
)
from sophia.cognition.tensors import byte_equal, content_digest
from test_continuing_memory import JournalDouble, coordinator

pytestmark = pytest.mark.unit

OCCURRED = datetime(2026, 12, 22, tzinfo=timezone.utc)


class RegistryDouble:
    def __init__(self):
        self.historical = {}
        self.current = {}

    def add(self, name, seed):
        generator = torch.Generator().manual_seed(seed)
        phase = torch.rand(WIDTH, generator=generator) * 2 * torch.pi
        cue = torch.polar(torch.ones_like(phase), phase)
        ref = GraphBindingRef(
            binding_id=f"binding-{name}-{seed}",
            node_uuid=f"node-{name}",
            name=name,
            node_type="Entity",
            meaning_digest=f"meaning-{name}-{seed}",
            representation=GRAPH_BINDING_REPRESENTATION,
            vector_digest=content_digest(cue),
            established_event_id=f"origin-{name}-{seed}",
        )
        binding = GraphBinding(ref, cue)
        self.historical[ref] = binding
        self.current[ref.node_uuid] = binding
        return binding

    def read(self, reference):
        if reference not in self.historical:
            raise GraphBindingIntegrityError("missing historical binding")
        return self.historical[reference]

    def resolve(self, reference):
        binding = self.current.get(reference.node_uuid)
        return binding if binding and binding.reference == reference else None


def annotation(
    event_id,
    bindings,
    *,
    conversation="chat",
    request=None,
    complete=True,
    role="user",
    include_text=True,
    raw_text=None,
):
    request = request or f"request-{event_id}"
    proposal_id = f"proposal-{event_id}"
    content = GraphAnnotation(
        proposal_event_id=proposal_id,
        proposal={
            "proposal_id": proposal_id,
            **(
                {
                    "raw_text": (
                        raw_text
                        if raw_text is not None
                        else f"Actual retained text {event_id} 🦉"
                    )
                }
                if include_text
                else {}
            ),
            "source_service": "hermes",
            "metadata": {
                "experience_delivery": {
                    "event_id": proposal_id,
                    "request_id": request,
                    "conversation_id": conversation,
                    "role": role,
                    "occurred_at": OCCURRED.isoformat(),
                }
            },
        },
        graph_result={"relevant_context": []},
        bindings=tuple(binding.reference for binding in bindings),
        bindings_complete=complete,
    )
    return Experience(
        life_id="test-life",
        event_id=event_id,
        conversation_id=conversation,
        request_id=request,
        kind=ExperienceKind.PROCESSING_RESULT,
        source="sophia",
        role="graph_bound_annotation",
        occurred_at=OCCURRED,
        related_event_ids=(proposal_id,),
        content_json=content.model_dump_json(),
    )


def admit(service, event_id, bindings, **options):
    return service.admit(
        annotation(event_id, bindings, **options),
        torch.stack([binding.cue for binding in bindings]),
    )


@pytest.fixture
def setup():
    registry = RegistryDouble()
    bindings = tuple(registry.add(name, seed) for seed, name in enumerate("ABCXY"))
    memory = ContinuingMemory(JournalDouble(), "test-life")
    service = coordinator(memory)
    try:
        yield service, memory, registry, bindings
    finally:
        memory.close()


def ask(query, memory, *bindings, before=None, complete=True):
    return query.query(
        bindings,
        bindings_complete=complete,
        conversation_id="chat",
        request_id="current",
        before_sequence=before if before is not None else memory.sequence + 1,
    )


def same_name_node(registry, a):
    other = GraphBinding(
        a.reference.model_copy(
            update={"binding_id": "another-A", "node_uuid": "another-node"}
        ),
        a.cue.clone(),
    )
    registry.historical[other.reference] = other
    registry.current[other.reference.node_uuid] = other
    return other


def test_same_name_match_cannot_block_or_supply_another_nodes_evidence(setup):
    service, memory, registry, (a, _, _, x, y) = setup
    other = same_name_node(registry, a)
    query = AssociationQuery(service, registry)
    admit(service, "other", (other, y))
    miss = ask(query, memory, a)
    assert miss.matched_count == 1
    assert miss.status == "miss" and not miss.evidence
    admit(service, "exact", (a, x))
    inspections = []
    result = query.query(
        (a,),
        bindings_complete=True,
        conversation_id="chat",
        request_id="current",
        before_sequence=memory.sequence + 1,
        inspection=inspections.append,
    )
    assert result.status == "accepted"
    assert result.associated == x.reference
    assert result.matched_count == 2 and result.supporting_count == 1
    assert [item.event_id for item in result.evidence] == ["exact"]
    assert inspections[0].eligible_count == 1
    assert {row.event_id: row.disposition for row in inspections[0].candidates} == {
        "other": "excluded_binding",
        "exact": "selected_contribution",
    }
    assert ask(query, memory, other).associated == y.reference


def test_shared_content_cue_keeps_distinct_grounded_references(setup):
    service, memory, registry, (a, b, c, x, y) = setup
    other = same_name_node(registry, a)
    admit(service, "prior", (a, other, x))
    query = AssociationQuery(service, registry)
    result = ask(query, memory, a, other)
    assert result.status == "accepted"
    assert result.cues == (a.reference, other.reference)
    assert "groups" not in result.model_dump(mode="json")
    assert AssociationResult.model_validate_json(result.model_dump_json()) == result
    assert result.associated == x.reference
    assert ask(query, memory, a, a).status == "invalid"
    # Same bytes claimed for a different meaning must still fail closed.
    collision = GraphBinding(
        b.reference.model_copy(update={"vector_digest": a.reference.vector_digest}),
        a.cue.clone(),
    )
    registry.current[b.reference.node_uuid] = collision
    assert ask(query, memory, a, collision).status == "invalid"


def test_actual_recall_changed_cues_exclusions_and_no_extra_tie(setup):
    service, memory, registry, (a, b, c, x, y) = setup
    query = AssociationQuery(service, registry)
    supporting = admit(service, "support", (a, b, x), role="assistant")
    admit(service, "cue-only", (a, b))
    admit(service, "other-cue", (a, c, y))
    admit(service, "cross-conversation", (a, b, y), conversation="elsewhere")
    admit(service, "same-request", (a, b, y), request="current")
    before = memory.sequence + 1
    # The generic recall can see this occurrence, but the selection's temporal
    # boundary must exclude it regardless of the current state of memory.
    admit(service, "future", (a, b, y))

    recall = Mock(wraps=service.recall)
    service.recall = recall
    inspections = []
    result = query.query(
        (b, a),
        bindings_complete=True,
        conversation_id="chat",
        request_id="current",
        before_sequence=before,
        inspection=inspections.append,
    )
    assert recall.call_count == 1
    assert byte_equal(recall.call_args.args[0], torch.stack([b.cue, a.cue]))
    assert result.status == "accepted"
    assert result.associated == x.reference
    assert result.matched_count == 5
    assert len(inspections) == 1
    measured = inspections[0]
    assert measured.before_sequence == before
    assert measured.matched_count == 5
    assert measured.earlier_count == 4
    assert measured.same_conversation_count == 3
    assert measured.distinct_request_count == 2
    assert measured.eligible_count == 2
    assert measured.distinct_extra_count == 1
    assert measured.duration_ms is not None and measured.duration_ms >= 0
    assert measured.recall_minimum == ASSOCIATION_RECALL_MINIMUM
    assert measured.score_availability == "unavailable"
    assert measured.candidates_omitted_count == 0
    assert measured.candidates is not None
    candidate_by_id = {member.event_id: member for member in measured.candidates}
    assert {
        identity: candidate.disposition
        for identity, candidate in candidate_by_id.items()
    } == {
        "support": "selected_contribution",
        "cue-only": "eligible_no_extra",
        "cross-conversation": "excluded_conversation",
        "same-request": "excluded_request",
        "future": "excluded_sequence",
    }
    selected = candidate_by_id["support"]
    assert selected.proposal_event_id == "proposal-support"
    assert selected.sequence == supporting.sequence
    assert selected.whole_digest == supporting.whole_digest
    assert selected.material_members_digest == supporting.material_members_digest
    assert selected.cue_members_digest == supporting.cue_members_digest
    assert selected.extras == (x.reference,)
    assert (selected.source, selected.role) == ("sophia", "graph_bound_annotation")
    assert candidate_by_id["cross-conversation"].conversation_id == "elsewhere"
    assert {member.event_id for member in result.evidence} == {
        "support",
        "cue-only",
    }
    assert result.supporting_count == 1
    assert (
        AssociationEvidence(
            event_id="support",
            proposal_event_id="proposal-support",
            sequence=supporting.sequence,
            whole_digest=supporting.whole_digest,
            material_members_digest=supporting.material_members_digest,
            cue_members_digest=supporting.cue_members_digest,
        )
        in result.evidence
    )
    assert AssociationResult.model_validate_json(result.model_dump_json()) == result
    context = context_item(result)
    assert context is not None
    assert context["node_uuid"] == x.reference.node_uuid
    assert context["kind"] == "association"
    assert context["association"] == {
        "relation": "shared_mention",
        "cue_names": ["B", "A"],
        "evidence_status": "unverified",
        "supporting_count": 1,
        "evidence": [
            {
                "event_id": "proposal-support",
                "annotation_event_id": "support",
                "sequence": supporting.sequence,
                "whole_digest": supporting.whole_digest,
                "occurred_at": OCCURRED.isoformat(),
                "source": "hermes",
                "role": "assistant",
                "text": "Actual retained text support 🦉",
                "mentions": [
                    {
                        "node_uuid": ref.node_uuid,
                        "name": ref.name,
                        "type": ref.node_type,
                    }
                    for ref in (a.reference, b.reference, x.reference)
                ],
            }
        ],
    }

    assert ask(query, memory, a, c, before=before).associated == y.reference
    assert ask(query, memory, b, c, before=before).status == "miss"
    assert ask(query, memory, a, b, x, before=before).status == "miss"
    assert ask(query, memory, a, b, before=before).associated == x.reference


def test_group_view_preserves_source_members_without_candidates_and_marks_limits(
    monkeypatch,
):
    from sophia.cognition import inspection
    from test_language_decisions import InspectableJournal

    journal = InspectableJournal()
    memory = ContinuingMemory(journal, "test-life")
    try:
        service = coordinator(memory)
        registry = RegistryDouble()
        a, x, y, z = (registry.add(name, i) for i, name in enumerate("AXYZ"))
        admit(service, "first", (a, x, y), raw_text="A X Y")
        admit(service, "second", (a, y, z), raw_text="A Y Z")
        result = ask(AssociationQuery(service, registry), memory, a)
        service.admit(
            Experience(
                life_id="test-life",
                event_id="query",
                conversation_id="chat",
                request_id="current",
                kind=ExperienceKind.RECOLLECTION,
                source="sophia",
                role="association_query",
                occurred_at=OCCURRED,
                content_json=result.model_dump_json(),
            )
        )
        inspector = inspection.CognitiveInspector(journal, service)
        owner = inspector.event("test-life", "query")
        assert owner.detail.candidates is None
        first, second = (
            ref for ref in owner.references if ref.relation == "selected_contribution"
        )
        one = inspector.event("test-life", first.id)
        two = inspector.event("test-life", second.id)
        assert one.detail.contribution.text == "A X Y"
        assert two.detail.contribution.text == "A Y Z"
        # Y occurs twice and is selected only by the first group.
        assert [
            ref.label for ref in one.references if ref.relation == "selected_member"
        ] == ["X", "Y"]
        assert [
            ref.label for ref in two.references if ref.relation == "selected_member"
        ] == ["Z"]
        monkeypatch.setattr(inspection, "_GROUP_LIMIT", 1)
        limited = inspector.event("test-life", "query")
        assert limited.availability == "partial" and limited.detail.evidence_truncated
        assert "1 of 2" in limited.reason
        assert [
            ref for ref in limited.references if ref.relation == "selected_contribution"
        ] == [first]
        monkeypatch.setattr(inspection, "_INTERACTION_TEXT_LIMIT", 2)
        shortened = inspector.event("test-life", first.id)
        assert shortened.detail.contribution.text == "A "
        assert (
            shortened.detail.evidence_truncated and shortened.availability == "partial"
        )
        assert memory.sequence == 3
    finally:
        memory.close()


@pytest.mark.parametrize("first", ["x", "y"])
def test_unequal_frequency_and_order_preserve_all_shared_mentions(setup, first):
    service, memory, registry, (a, b, _, x, y) = setup
    query = AssociationQuery(service, registry)
    groups = (x, x, y) if first == "x" else (y, x, x)
    for index, extra in enumerate(groups):
        admit(service, str(index), (a, b, extra))
    for ordered in [(a, b), (b, a)]:
        inspected = []
        result = query.query(
            ordered,
            bindings_complete=True,
            conversation_id="chat",
            request_id="current",
            before_sequence=memory.sequence + 1,
            inspection=inspected.append,
        )
        assert result.status == "multiple"
        assert result.matched_count == 3
        assert len(result.evidence) == 3
        assert result.supporting_count == 0 and result.contribution is None
        assert AssociationResult.model_validate_json(result.model_dump_json()) == result
        items = context_items(result)
        assert [item["name"] for item in items] == (
            ["X", "Y"] if first == "x" else ["Y", "X"]
        )
        for item in items:
            (support,) = item["association"]["evidence"]
            index = groups.index(x if item["name"] == "X" else y)
            assert support["annotation_event_id"] == str(index)
            assert support["text"] == f"Actual retained text {index} 🦉"
            assert item["association"]["evidence_status"] == "unverified"
        assert context_item(result) is None
        candidates = inspected[0].candidates
        assert candidates is not None and len(candidates) == 3
        assert (
            sum(item.disposition == "selected_contribution" for item in candidates) == 2
        )
        assert {item.extras[0].node_uuid for item in candidates} == {
            x.reference.node_uuid,
            y.reference.node_uuid,
        }


@pytest.mark.parametrize(
    "failure", ["stale", "missing", "incomplete", "changed-vector"]
)
def test_recall_requires_current_grounding_and_exact_member_bytes(setup, failure):
    service, memory, registry, (a, b, _, x, _) = setup
    bindings = (a, b, x)
    if failure == "changed-vector":
        # Cosine recall accepts the same direction with different bytes. The
        # independent exact member check must still refuse this annotation.
        service.admit(
            annotation("prior", bindings), torch.stack([a.cue, b.cue, 2 * x.cue])
        )
    else:
        admit(service, "prior", bindings, complete=failure != "incomplete")
    if failure == "stale":
        registry.add("X", 123)
    elif failure == "missing":
        del registry.historical[x.reference]
    query = AssociationQuery(service, registry)
    result = ask(query, memory, a, b)
    assert result.status == (
        "invalid" if failure in {"missing", "changed-vector"} else "ambiguous"
    )
    assert result.matched_count == 1
    assert result.evidence[0].event_id == "prior"
    assert result.contribution is None
    assert context_item(result) is None


def test_query_unavailable_invalid_and_absent_inputs(setup):
    service, memory, registry, (a, b, c, x, _) = setup
    admit(service, "prior", (a, b, x))
    query = AssociationQuery(service, registry)
    recall = Mock(wraps=service.recall)
    service.recall = recall
    assert ask(query, memory).status == "no_cue"
    assert ask(query, memory, a, complete=False).status == "unavailable"
    assert ask(query, memory, GraphBinding(a.reference, 2 * a.cue)).status == "invalid"
    assert ask(query, memory, a, a).status == "invalid"
    assert recall.call_count == 0
    assert ask(query, memory, c).status == "miss"
    assert recall.call_count == 1
    recall.side_effect = ValueError("decode failure")
    assert ask(query, memory, a, b).status == "invalid"
    recall.side_effect = ConnectionError("backend unavailable")
    assert ask(query, memory, a, b).status == "unavailable"
    recall.side_effect = None
    registry.add("A", 456)
    assert ask(query, memory, a, b).status == "unavailable"
    assert recall.call_count == 3


def test_structured_only_evidence_and_repeated_reference_reads(setup):
    service, memory, registry, (a, b, _, x, _) = setup
    admit(service, "structured", (a, b, x), include_text=False)
    admit(service, "repeat", (a, b, x))
    read = Mock(wraps=registry.read)
    resolve = Mock(wraps=registry.resolve)
    registry.read = read
    registry.resolve = resolve
    query = AssociationQuery(service, registry)
    result = ask(query, memory, a, b)
    assert result.status == "accepted"
    assert result.matched_count == 2
    assert result.supporting_count == 2
    assert read.call_count == resolve.call_count == 3
    item = context_item(result)
    assert item is not None
    structured = next(
        member
        for member in item["association"]["evidence"]
        if member["annotation_event_id"] == "structured"
    )
    assert structured["text"] is None
    assert structured["mentions"] == [
        {"node_uuid": ref.node_uuid, "name": ref.name, "type": ref.node_type}
        for ref in (a.reference, b.reference, x.reference)
    ]


def test_all_supporting_occurrences_referenced_with_one_deterministic_contribution(
    setup,
    monkeypatch,
):
    service, memory, registry, (a, b, _, x, _) = setup
    query = AssociationQuery(service, registry)
    first = admit(
        service, "first", (a, b, x), raw_text="First actual supporting text 🦉"
    )
    baseline = ask(query, memory, a, b)
    assert baseline.contribution is not None
    assert baseline.contribution.text == "First actual supporting text 🦉"

    # Unique large source payloads remain in continuing memory. Only their
    # exact receipt identities should grow the saved associative decision.
    later = {}
    for index in range(4):
        event_id = f"later-{index}"
        text = f"{event_id} actual later supporting text. " * 50
        later[event_id] = text
        admit(service, event_id, (a, b, x), raw_text=text)

    original_recall = service.recall
    assert {
        match.experience.event_id: match.experience.content["proposal"]["raw_text"]
        for match in original_recall(torch.stack([a.cue, b.cue]))
    } == {
        "first": "First actual supporting text 🦉",
        **later,
    }
    service.recall = Mock(
        side_effect=lambda cues: tuple(
            sorted(
                original_recall(cues),
                key=lambda match: match.receipt.sequence,
                reverse=True,
            )
        )
    )
    monkeypatch.setattr(associative_enrichment, "MAX_INSPECTED_CANDIDATES", 2)
    inspected = []
    result = query.query(
        (a, b),
        bindings_complete=True,
        conversation_id="chat",
        request_id="current",
        before_sequence=memory.sequence + 1,
        inspection=inspected.append,
    )
    assert service.recall.call_count == 1
    assert inspected[0].candidates_omitted_count == 3
    candidates = inspected[0].candidates
    assert candidates is not None
    assert [item.event_id for item in candidates] == ["later-3", "later-2"]
    assert all(item.disposition == "eligible_supporting" for item in candidates)
    assert result.status == "accepted"
    assert result.supporting_count == result.matched_count == 5
    assert {member.event_id for member in result.evidence} == {"first", *later}
    assert result.contribution == baseline.contribution
    assert result.contribution.sequence == first.sequence
    context = context_item(result)
    assert context is not None and len(context["association"]["evidence"]) == 1
    assert (
        context["association"]["evidence"][0]["text"]
        == "First actual supporting text 🦉"
    )
    assert context["association"]["supporting_count"] == 5
    compact = result.model_dump_json()
    assert "actual later supporting text" not in compact
    assert "content_json" not in compact and "graph_result" not in compact
    assert compact.count("First actual supporting text") == 1
    assert len(compact) - len(baseline.model_dump_json()) < 4 * 512


def test_candidate_capture_records_unassessed_eligible_row_after_invalid_result(setup):
    service, memory, registry, (a, b, _, x, _) = setup
    # The first occurrence matches the same direction with changed bytes;
    # the second should be eligible but must never be reported as verified.
    service.admit(
        annotation("broken", (a, b, x)), torch.stack([a.cue, b.cue, 2 * x.cue])
    )
    admit(service, "valid", (a, b, x))
    service.admit(
        annotation("other-role", (a, b, x)).model_copy(
            update={"role": "other_processing"}
        ),
        torch.stack([a.cue, b.cue, x.cue]),
    )
    original_recall = service.recall
    service.recall = Mock(
        side_effect=lambda cues: tuple(
            sorted(original_recall(cues), key=lambda match: match.receipt.sequence)
        )
    )
    observed = []
    result = AssociationQuery(service, registry).query(
        (a, b),
        bindings_complete=True,
        conversation_id="chat",
        request_id="current",
        before_sequence=memory.sequence + 1,
        inspection=observed.append,
    )
    assert result.status == "invalid"
    assert service.recall.call_count == 1
    assert observed[0].candidates is not None
    assert [(row.event_id, row.disposition) for row in observed[0].candidates] == [
        ("broken", "invalid"),
        ("valid", "not_assessed"),
        ("other-role", "excluded_role"),
    ]


def test_no_recall_and_zero_matches_remain_distinct_from_legacy_inspection(setup):
    service, memory, registry, (a, _, _, _, _) = setup
    query = AssociationQuery(service, registry)
    observed = []
    query.query(
        (),
        bindings_complete=True,
        conversation_id="chat",
        request_id="current",
        before_sequence=memory.sequence + 1,
        inspection=observed.append,
    )
    assert observed[-1].candidates is None
    assert observed[-1].recall_minimum is None
    query.query(
        (a,),
        bindings_complete=True,
        conversation_id="chat",
        request_id="current",
        before_sequence=memory.sequence + 1,
        inspection=observed.append,
    )
    assert observed[-1].candidates == ()
    assert observed[-1].candidates_omitted_count == 0
    assert observed[-1].recall_minimum == ASSOCIATION_RECALL_MINIMUM
    legacy = AssociationQueryInspection.model_validate(
        {"before_sequence": 1, "matched_count": 0}
    )
    assert legacy.candidates is None and legacy.recall_minimum is None


def test_malformed_decoded_annotation_keeps_occurrence_reference(setup):
    service, memory, registry, (a, b, _, x, _) = setup
    broken = annotation("broken", (a, b, x)).model_copy(
        update={"content_json": '{"missing":"annotation"}'}
    )
    receipt = service.admit(broken, torch.stack([a.cue, b.cue, x.cue]))
    result = ask(AssociationQuery(service, registry), memory, a, b)
    assert result.status == "invalid"
    assert result.contribution is None and result.supporting_count == 0
    assert result.evidence == (
        AssociationEvidence(
            event_id="broken",
            proposal_event_id=None,
            sequence=receipt.sequence,
            whole_digest=receipt.whole_digest,
            material_members_digest=receipt.material_members_digest,
            cue_members_digest=receipt.cue_members_digest,
        ),
    )


def test_legacy_plan_replays_exact_result_context_and_occurrence_order():
    registry = RegistryDouble()
    a, x = (registry.add(name, seed) for seed, name in enumerate("AX"))
    later = annotation("later", (a, x), role="assistant", include_text=False)
    earlier = annotation("earlier", (a, x), raw_text="Old exact text 🦉")
    cue_only = annotation("cue-only", (a,))
    # The previous result format serialized every applicable decoded experience
    # in recall order. Replaying it must preserve even a nonchronological order.
    original = {
        "status": "accepted",
        "cues": [a.reference.model_dump(mode="json")],
        "associated": x.reference.model_dump(mode="json"),
        "evidence": [
            {
                "experience": experience.model_dump(mode="json"),
                "sequence": sequence,
                "whole_digest": digest,
            }
            for experience, sequence, digest in (
                (later, 4, "later-whole"),
                (cue_only, 2, "cue-whole"),
                (earlier, 1, "earlier-whole"),
            )
        ],
        "matched_count": 3,
        "reason": None,
    }
    stored = canonical_json(original)
    result = LegacyAssociationResult.model_validate_json(stored)
    assert canonical_json(result.model_dump(mode="json")) == stored
    assert recalled_event_ids(result) == ("later", "cue-only", "earlier")
    mentions = [
        {"node_uuid": ref.node_uuid, "name": ref.name, "type": ref.node_type}
        for ref in (a.reference, x.reference)
    ]
    assert context_item(result) == {
        "kind": "association",
        "node_uuid": x.reference.node_uuid,
        "name": x.reference.name,
        "type": x.reference.node_type,
        "representation": x.reference.representation,
        "association": {
            "relation": "shared_mention",
            "cue_names": [a.reference.name],
            "evidence_status": "unverified",
            "evidence": [
                {
                    "event_id": "proposal-later",
                    "annotation_event_id": "later",
                    "sequence": 4,
                    "whole_digest": "later-whole",
                    "occurred_at": OCCURRED.isoformat(),
                    "source": "hermes",
                    "role": "assistant",
                    "text": None,
                    "mentions": mentions,
                },
                {
                    "event_id": "proposal-earlier",
                    "annotation_event_id": "earlier",
                    "sequence": 1,
                    "whole_digest": "earlier-whole",
                    "occurred_at": OCCURRED.isoformat(),
                    "source": "hermes",
                    "role": "user",
                    "text": "Old exact text 🦉",
                    "mentions": mentions,
                },
            ],
        },
    }
    missed = {
        **original,
        "status": "miss",
        "associated": None,
        "evidence": [original["evidence"][1]],
        "matched_count": 1,
        "reason": "no additional grounded member in prior matching experiences",
    }
    missed_json = canonical_json(missed)
    missed_result = LegacyAssociationResult.model_validate_json(missed_json)
    assert canonical_json(missed_result.model_dump(mode="json")) == missed_json
    assert recalled_event_ids(missed_result) == ("cue-only",)
    assert context_item(missed_result) is None
