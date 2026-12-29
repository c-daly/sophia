"""Graph changes use the ordinary journal, cues, and immutable AM history."""

from unittest.mock import Mock
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
import torch

from sophia.api.app import _build_maintenance_handlers
from sophia.cognition.continuing_memory import ContinuingMemory
from sophia.cognition.experience import ExperienceKind, canonical_json
from sophia.cognition.graph_bindings import _meaning_cue
from sophia.cognition.maintenance import MembershipReview
from sophia.maintenance.changes import after_changes, record_membership
from sophia.maintenance.config import MaintenanceConfig
from tests.maintenance.test_type_correction import FakeHCG
from test_continuing_memory import JournalDouble, coordinator, experience

pytestmark = pytest.mark.unit


def graph(prefix="original"):
    part, animal = f"{prefix}-part", f"{prefix}-whole"
    return FakeHCG(
        nodes=[
            {"uuid": part, "name": "Tusk", "type": "entity"},
            {"uuid": animal, "name": "Narwhal", "type": "entity"},
        ],
        edges=[
            {
                "id": f"{prefix}-reason",
                "source": part,
                "relation": "PART_OF",
                "target": animal,
            }
        ],
        memberships={part: "marine_mammal", animal: "marine_mammal"},
    )


def correction(hcg, review):
    return _build_maintenance_handlers(
        MaintenanceConfig(),
        hcg,
        lambda: pytest.fail("unnecessary vector connection"),
        None,
        "",
        review=review,
    )["type_correction"]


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
        review = MembershipReview(hcg, service) if enabled else None
        run = correction(hcg, review)
        run()
        assert len(hcg.writes) == 2
        run()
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
                and result.kind == ExperienceKind.CORRECTION
            )
            content = result.content
            assert content["subject"]["name"] == "Tusk"
            assert content["before"]["name"] == "marine_mammal"
            assert content["after"]["name"] == "entity"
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
        correction(hcg, MembershipReview(hcg, service))()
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


@pytest.mark.parametrize("damage", ["missing", "replaced", "placeholder", "ambiguous"])
def test_unverified_changes_do_not_enter_memory(damage):
    hcg = graph()
    changes = []
    correction(hcg, changes.extend)()
    (change,) = changes
    if damage == "missing":
        hcg.delete_edge(change.edge)
    if damage == "replaced":
        hcg.delete_edge(change.edge)
        hcg.add_edge(change.child, change.parent, "IS_A")
    if damage == "placeholder":
        hcg.nodes[change.child]["name"] = change.child
    if damage == "ambiguous":
        hcg.add_edge(change.child, change.previous, "IS_A")
    service = Mock()
    MembershipReview(hcg, service)(changes)
    service.admit.assert_not_called()
    service.review_changes.assert_not_called()


def test_review_failure_never_retries_a_graph_write_or_masks_a_graph_error():
    review = Mock(side_effect=RuntimeError("AM unavailable"))
    hcg = graph()
    correction(hcg, review)()
    assert len(hcg.writes) == 2
    review.assert_called_once()

    def partial():
        record_membership("a", None, "b", "e")
        raise ValueError("later graph error")

    with pytest.raises(ValueError, match="later graph error"):
        after_changes(partial, review)()
    assert review.call_count == 2
    after_changes(lambda: None, review)()
    assert review.call_count == 2


def test_jobs_do_not_share_captured_writes():
    barrier = Barrier(2)

    def job(child):
        changes = []

        def write():
            barrier.wait(timeout=5)
            record_membership(child, None, "parent", "edge")

        after_changes(write, changes.extend)()
        return [c.child for c in changes]

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(job, ["one", "two"])) == [["one"], ["two"]]
