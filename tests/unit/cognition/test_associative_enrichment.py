"""Qualify shared-mention selection against actual continuing-memory recall."""

from datetime import datetime, timezone
from unittest.mock import Mock

import pytest
import torch

from sophia.cognition.associative_enrichment import (
    AssociationQuery,
    AssociationResult,
    GraphAnnotation,
    context_item,
)
from sophia.cognition.continuing_memory import ContinuingMemory
from sophia.cognition.experience import WIDTH, Experience, ExperienceKind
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
):
    request = request or f"request-{event_id}"
    proposal_id = f"proposal-{event_id}"
    content = GraphAnnotation(
        proposal_event_id=proposal_id,
        proposal={
            "proposal_id": proposal_id,
            **(
                {"raw_text": f"Actual retained text {event_id} 🦉"}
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
    result = ask(query, memory, b, a, before=before)
    assert recall.call_count == 1
    assert byte_equal(recall.call_args.args[0], torch.stack([b.cue, a.cue]))
    assert result.status == "accepted"
    assert result.associated == x.reference
    assert result.matched_count == 5
    assert {member.experience.event_id for member in result.evidence} == {
        "support",
        "cue-only",
    }
    assert AssociationResult.model_validate_json(result.model_dump_json()) == result
    context = context_item(result)
    assert context is not None
    assert context["node_uuid"] == x.reference.node_uuid
    assert context["kind"] == "association"
    assert context["association"] == {
        "relation": "shared_mention",
        "cue_names": ["B", "A"],
        "evidence_status": "unverified",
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


@pytest.mark.parametrize("first", ["x", "y"])
def test_unequal_frequency_and_order_cannot_break_a_conflict(setup, first):
    service, memory, registry, (a, b, _, x, y) = setup
    query = AssociationQuery(service, registry)
    groups = (x, x, y) if first == "x" else (y, x, x)
    for index, extra in enumerate(groups):
        admit(service, str(index), (a, b, extra))
    for ordered in [(a, b), (b, a)]:
        result = ask(query, memory, *ordered)
        assert result.status == "ambiguous"
        assert result.matched_count == 3
        assert len(result.evidence) == 3
        assert context_item(result) is None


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
    assert result.evidence[0].experience.event_id == "prior"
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
