"""Independent challenges based on directed structural evidence."""

from __future__ import annotations

from unittest.mock import Mock

import pytest

from sophia.hcg_client.relationships import Relationship, StaleRelationship
from sophia.maintenance.type_correction_handler import TypeCorrectionHandler


def candidate(relation="PART_OF", parents=("group",), name="tool", edge_id="witness"):
    hcg = Mock()
    trigger = dict(source="part", target="whole", relation=relation, id=edge_id)
    hcg.list_all_edges.return_value = [trigger]
    memberships = {
        "part": {p: "p-" + p for p in parents},
        "whole": {"group": "w-group", "also": "w-also", "different": "w-different"},
    }
    hcg.get_is_a_edges.return_value = memberships
    hcg.get_nodes_batch.side_effect = lambda keys: [
        dict(uuid=k, name=name if k == "group" else k, type="entity") for k in keys
    ]

    def read(claim):
        if claim == Relationship.of(trigger):
            return dict(trigger)
        assert claim.relation == "IS_A"
        return dict(
            source=claim.source,
            target=claim.target,
            relation="IS_A",
            id=memberships[claim.source][claim.target],
        )

    hcg.relationships.has_origin.return_value = False
    hcg.relationships.read.side_effect = read
    return hcg


def run(hcg):
    TypeCorrectionHandler(hcg=hcg, config=None).run()
    hcg.delete_edge.assert_not_called()
    hcg.delete_edges_between.assert_not_called()
    hcg.update_node.assert_not_called()


@pytest.mark.parametrize(
    ("relation", "subject"),
    [
        ("PART_OF", "part"),
        ("ATTACHED_TO", "part"),
        ("HAS_PART", "whole"),
        ("PRODUCES", "whole"),
    ],
)
def test_each_shared_parent_is_considered_by_identity(relation, subject):
    h = candidate(relation, ("unrelated", "group", "also"))
    run(h)
    calls = h.relationships.apply.call_args_list
    assert len(calls) == 2
    assert {c.args[0] for c in calls} == {
        Relationship(subject, "IS_A", k) for k in ("group", "also")
    }
    for call in calls:
        claim, action, evidence = call.args
        assert action == "challenge"
        assert evidence.trigger == ("part", relation, "whole", "witness")
        assert evidence.origin == "witness"
        assert Relationship.of(call.kwargs["expected"]) == claim
        trigger, peer = call.kwargs["prerequisites"]
        assert trigger["id"] == "witness"
        assert peer["target"] == claim.target and peer["source"] != subject


@pytest.mark.parametrize(
    "name",
    [
        "entity",
        "concept",
        "process",
        "root",
        "node",
        "cognition",
        "_cognition",
        "reserved_system",
        "",
        None,
    ],
)
def test_realm_roots_and_reserved_types_are_not_candidates(name):
    h = candidate(name=name)
    run(h)
    h.relationships.apply.assert_not_called()


@pytest.mark.parametrize(
    "args",
    [
        {"relation": "IS_A"},
        {"relation": "RELATED_TO"},
        {"edge_id": None},
        {"parents": ()},
        {"parents": ("unrelated",)},
    ],
)
def test_no_objection_without_shared_type_and_identifiable_trigger(args):
    h = candidate(**args)
    run(h)
    h.relationships.apply.assert_not_called()


@pytest.mark.parametrize(
    "damage", ["part", "whole", "changed_trigger", "gone", "retired"]
)
def test_revalidates_both_exact_memberships_and_the_actual_trigger(damage):
    h = candidate()
    read = h.relationships.read.side_effect

    def changed(claim):
        current = read(claim)
        if (claim.source == damage and claim.relation == "IS_A") or (
            claim.relation == "PART_OF" and damage == "changed_trigger"
        ):
            current["id"] = "different"
        if claim.relation == "PART_OF" and damage == "gone":
            return None
        if damage == "retired":
            current["withdrawn"] = True
        return current

    h.relationships.read.side_effect = changed
    run(h)
    h.relationships.apply.assert_not_called()


def test_changed_candidate_cannot_prevent_review_of_another_branch():
    h = candidate(parents=("also", "group"))
    h.relationships.apply.side_effect = [
        StaleRelationship("changed during recall"),
        None,
    ]
    run(h)
    assert h.relationships.apply.call_count == 2


def test_scan_limit_does_not_turn_a_membership_into_a_trigger():
    h = candidate()
    run(h)
    h.get_is_a_edges.assert_called_once_with(["part", "whole"])
    h.relationships.apply.assert_called_once()


@pytest.mark.parametrize(
    "properties",
    [
        {"assertion": "denied"},
        {"assertion": "unasserted"},
        {"derivation": "imagined"},
        {"polarity": "uncertain"},
    ],
)
def test_unasserted_or_imagined_structure_cannot_challenge_a_membership(properties):
    h = candidate()
    h.list_all_edges.return_value[0]["properties"] = properties
    run(h)
    h.relationships.apply.assert_not_called()


def test_already_reviewed_witness_skips_associative_lookup(monkeypatch):
    h = candidate()
    h.relationships.has_origin.return_value = True
    recall = Mock()
    monkeypatch.setattr("sophia.maintenance.changes.consult", recall)
    run(h)
    recall.assert_not_called()
    h.relationships.apply.assert_not_called()
