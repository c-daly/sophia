"""Graph changes use the ordinary journal, cues, and immutable AM history."""

import asyncio
from dataclasses import replace
from datetime import datetime, timezone
from unittest.mock import Mock
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
import torch

from sophia.cognition.continuing_memory import ContinuingMemory
from sophia.cognition.experience import ExperienceKind, canonical_json
from sophia.cognition.graph_bindings import _meaning_cue
from sophia.cognition.maintenance import RelationshipReview, _position
from sophia.cognition.associative_enrichment import GraphAnnotation
from sophia.hcg_client.relationships import Evidence, Relationship, Change
from sophia.maintenance.changes import after_changes, life_id, recovery
from test_continuing_memory import JournalDouble, coordinator, experience

pytestmark = pytest.mark.unit


def change(prefix="original"):
    part, animal, mammal = (f"{prefix}-{name}" for name in ("part", "animal", "mammal"))
    return Change(
        f"{prefix}-event",
        datetime.now(timezone.utc).isoformat(),
        Relationship(part, "IS_A", mammal),
        f"{prefix}-edge",
        "challenge",
        Evidence(
            "structural_review",
            origin=f"{prefix}-reason",
            trigger=(part, "PART_OF", animal, f"{prefix}-reason"),
            supporting=(f"{prefix}-positive",),
            opposing=(f"{prefix}-negative",),
        ),
        {
            key: dict(uuid=key, name=name, type="entity")
            for key, name in [
                (part, "Tusk"),
                (animal, "Narwhal"),
                (mammal, "marine_mammal"),
            ]
        },
    )


def graph(prefix="original"):
    hcg = Mock()
    hcg.relationships.pending.side_effect = [[change(prefix)], []]
    return hcg


def heard(event_id, text):
    return experience(event_id).model_copy(
        update={
            "kind": ExperienceKind.OBSERVATION,
            "role": "user",
            "content_json": canonical_json({"payload": {"text": text}}),
        }
    )


@pytest.mark.parametrize("enabled", [True, False])
def test_maintenance_changes_later_recall_without_changing_the_source(enabled):
    journal = JournalDouble()
    memory = ContinuingMemory(journal, "test-life")
    hcg = graph()
    service = coordinator(memory)
    try:
        original = heard("first", "I saw a tusk.")
        before = service.admit(original)
        service.admit(heard("unrelated", "Orchid"))
        review = RelationshipReview(hcg, service) if enabled else None
        if review:
            run = after_changes(lambda: None, review)
            run()
            run()
            hcg.relationships.acknowledge.assert_called_once_with(
                "test-life", ["original-event"]
            )
        assert memory.sequence == 2 + int(enabled)
    finally:
        memory.close()

    memory = ContinuingMemory(journal, "test-life")
    try:
        service = coordinator(memory)
        query = service.admit(heard("question", "Tusk?"))
        related = service.associate(query)
        assert before in related
        assert service.readback(before).experience == original
        assert len(related) == 1 + int(enabled)
        assert service.associate(query, conversation_id="conversation") == (before,)
        if enabled:
            (correction_receipt,) = [r for r in related if r != before]
            result = service.readback(correction_receipt).experience
            assert (
                result.role == "graph_maintenance"
                and result.kind == ExperienceKind.PROCESSING_RESULT
            )
            content = result.content
            assert content["subject"]["name"] == "Tusk"
            assert content["object"]["name"] == "marine_mammal"
            assert content["operation"] == "challenge"
            assert content["trigger"]["relation"] == "PART_OF"
            assert content["trigger"]["object"]["name"] == "Narwhal"
            assert service.associate(correction_receipt) == (before,)
            assert "original-" not in result.split_material()[0]
            assert result.event_id not in result.split_material()[0]
            assert (
                service.recall(_meaning_cue("Tusk", "entity").reshape(1, -1))[0].receipt
                == correction_receipt
            )
    finally:
        memory.close()


def test_renumbering_graph_handles_does_not_change_material_or_cues():
    def run(prefix):
        service = Mock(life_id="test-life")
        hcg = graph(prefix)
        RelationshipReview(hcg, service).deliver()
        occurrence, cues = service.admit.call_args.args
        return occurrence.split_material()[0], cues

    a, x = run("old")
    b, y = run("other")
    assert a == b and torch.equal(x, y)


def test_groups_derive_from_actual_repetition_and_survive_restart():
    journal = JournalDouble()
    memory = ContinuingMemory(journal, "test-life")
    try:
        service = coordinator(memory)
        receipts = [service.admit(heard(str(i), f"Narwhal tusk {i}")) for i in range(5)]
        assert service.review_changes(receipts) == len(receipts)
        assert memory.sequence == len(receipts)
    finally:
        memory.close()
    memory = ContinuingMemory(journal, "test-life")
    try:
        assert coordinator(memory).review_changes(receipts) == len(receipts)
        assert memory.sequence == len(receipts)
    finally:
        memory.close()


@pytest.mark.parametrize("damage", ["missing", "placeholder", "empty_name"])
def test_unverified_change_is_never_acknowledged(damage):
    hcg = graph()
    broken = change()
    if damage == "missing":
        del broken.nodes[broken.claim.source]
    else:
        broken.nodes[broken.claim.source]["name"] = (
            broken.claim.source if damage == "placeholder" else ""
        )
    hcg.relationships.pending.side_effect = [[broken]]
    service = Mock()
    RelationshipReview(hcg, service).deliver()
    service.admit.assert_not_called()
    service.review_changes.assert_not_called()
    hcg.relationships.acknowledge.assert_not_called()


def test_replay_of_prior_changes_preserves_each_event_in_order():
    first = change()
    second = replace(first, operation="withdraw", event_id="later")
    third = replace(first, operation="assert", event_id="restored")
    hcg = graph()
    hcg.relationships.pending.side_effect = [[first, second, third]] * 2
    hcg.relationships.acknowledge.side_effect = [RuntimeError("uncertain"), None]
    journal = JournalDouble()
    for attempt in range(2):
        memory = ContinuingMemory(journal, "test-life")
        try:
            service = coordinator(memory)
            review = RelationshipReview(hcg, service)
            if attempt:
                review.deliver()
            else:
                with pytest.raises(RuntimeError, match="uncertain"):
                    review.deliver()
            assert memory.sequence == 3
            seen = service.recall(_meaning_cue("Tusk", "entity")[None])
            assert [
                a.experience.content["operation"]
                for a in sorted(seen, key=lambda a: a.receipt.sequence)
            ] == ["challenge", "withdraw", "assert"]
        finally:
            memory.close()
    hcg.get_is_a_edges.assert_not_called()


def test_review_failure_never_retries_a_graph_write_or_masks_a_graph_error():
    review = Mock(life_id="active")
    review.deliver.side_effect = RuntimeError("AM unavailable")
    write = Mock(side_effect=ValueError("later graph error"))
    with pytest.raises(ValueError, match="later graph error"):
        after_changes(write, review)()
    write.assert_called_once()
    review.deliver.assert_called_once()
    assert life_id() is None


def test_jobs_do_not_share_review_lives():
    barrier = Barrier(2)

    def job(child):
        observed = []

        def write():
            barrier.wait(timeout=5)
            observed.append(life_id())

        after_changes(write, Mock(life_id=child))()
        assert life_id() is None
        return observed

    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(job, ["one", "two"])) == [["one"], ["two"]]


@pytest.mark.asyncio
async def test_delivery_retries_after_restart_without_new_graph_work_or_redis():
    review = Mock()
    review.deliver.side_effect = [RuntimeError("not ready"), None, None]
    async with recovery(review, interval=0.01):
        async with asyncio.timeout(2):
            while review.deliver.call_count < 2:
                await asyncio.sleep(0.002)
    calls = review.deliver.call_count
    await asyncio.sleep(0.02)
    assert review.deliver.call_count == calls


@pytest.mark.parametrize(
    ("mutations", "expected"),
    [
        ({}, True),
        ({"assertion": "denied"}, False),
        ({"assertion": "unasserted"}, None),
        ({"assertion": "affirmed", "modality": "possible"}, None),
    ],
)
def test_recalled_claim_needs_exact_direction_and_original_scope(mutations, expected):
    claim = Relationship("subject", "IS_A", "parent")
    edge = {
        "source_name": "earlier name",
        "target_name": "type",
        "relation": "IS_A",
        "properties": {"assertion": "affirmed", **mutations},
    }
    annotation = GraphAnnotation(
        proposal_event_id="original",
        proposal={"proposed_edges": [edge]},
        graph_result={
            "resolved_mentions": [
                {"name": "earlier name", "node_uuid": "subject"},
                {"name": "type", "node_uuid": "parent"},
            ]
        },
        bindings=(),
        bindings_complete=True,
    )
    assert _position(annotation, claim) is expected
    assert _position(annotation, Relationship("parent", "IS_A", "subject")) is None
    assert _position(annotation, Relationship("subject", "PART_OF", "parent")) is None
    annotation.graph_result["resolved_mentions"].append(
        {"name": "earlier name", "node_uuid": "other"}
    )
    assert _position(annotation, claim) is None


def test_graph_only_handler_retains_the_configured_life():
    observed = []
    after_changes(lambda: observed.append(life_id()), None, life="known-life")()
    assert observed == ["known-life"]
    assert life_id() is None


def test_failed_page_cannot_hide_the_next_change(monkeypatch):
    h = graph()
    page = [change(str(i)) for i in range(64)]
    final = change("good")
    h.relationships.pending.side_effect = [page, [final]]
    service = Mock(life_id="active")
    service.admit.return_value.event_id = final.event_id

    # Leave an entire batch pending. All later valid edits must still reach AM.
    def unavailable(entry):
        if entry != final:
            raise ValueError("malformed endpoint")
        return "{}", torch.empty(0)

    monkeypatch.setattr("sophia.cognition.maintenance._material", unavailable)
    RelationshipReview(h, service).deliver()
    h.relationships.acknowledge.assert_called_once_with("active", [final.event_id])
    assert h.relationships.pending.call_args.kwargs["after"] == page[-1]
