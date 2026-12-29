"""Tests for the deterministic structural type-correction handler (#504)."""

from __future__ import annotations

from unittest.mock import patch
from uuid import NAMESPACE_DNS, uuid5

import pytest

from sophia.maintenance.config import MaintenanceConfig
from sophia.maintenance.type_correction_handler import (
    build_type_correction_handler,
)

# The seeded `entity` realm root's real uuid5 (NOT the legacy `type_entity`
# slug). `_evict` resolves the eviction target by name and writes this uuid.
_ENTITY_UUID = str(uuid5(NAMESPACE_DNS, "logos.hcg.type.entity"))


def _parent_uuid(name):
    return str(uuid5(NAMESPACE_DNS, f"logos.hcg.type.{name}"))


class FakeHCG:
    """Minimal in-memory HCG: content nodes + reified edges, recording retypes."""

    def __init__(self, nodes, edges, memberships=None):
        # nodes: list of {uuid, type, ...}; edges: list of {id, source, target, relation}
        self.nodes = {n["uuid"]: dict(n) for n in nodes}
        self.edges = list(edges)
        self.updates = []  # (uuid, props)
        self._eid = 0
        self.writes = []  # (op, *args) -- edge writes done by placement.reparent
        # Seeded `entity` realm root (real uuid5), found by name via list_all_nodes.
        self.nodes[_ENTITY_UUID] = {
            "uuid": _ENTITY_UUID,
            "type": "type_definition",
            "name": "entity",
        }
        # Set graph membership independently of the content node's base type.
        for member, parent_name in (memberships or {}).items():
            parent = _parent_uuid(parent_name)
            self.nodes[parent] = {
                "uuid": parent,
                "name": parent_name,
                "type": "type_definition",
            }
            self.edges.append(
                {
                    "id": f"membership-{member}",
                    "source": member,
                    "target": parent,
                    "relation": "IS_A",
                }
            )

    def list_all_nodes(self, node_type=None):
        return [
            n
            for n in self.nodes.values()
            if node_type is None or n.get("type") == node_type
        ]

    def get_all_type_definitions(self):
        return [
            {"uuid": n["uuid"], "name": n.get("name"), "properties": dict(n)}
            for n in self.nodes.values()
            if n.get("type") == "type_definition"
        ]

    def list_all_edges(self, relation_type=None, limit=1000):
        return [
            e
            for e in self.edges
            if relation_type is None or e["relation"] == relation_type
        ]

    def get_nodes_batch(self, uuids):
        return [self.nodes[u] for u in uuids if u in self.nodes]

    def get_unique_is_a_parents(self, uuids):
        result = {}
        for child in uuids:
            parents = _parents(self, child)
            if len(parents) == 1:
                result[child] = parents[0]
        return result

    def get_unique_is_a_edges(self, uuids):
        parents = self.get_unique_is_a_parents(uuids)
        return {
            edge["source"]: (edge["target"], edge["id"])
            for edge in self.edges
            if edge["relation"] == "IS_A" and edge["source"] in parents
        }

    def update_node(self, uuid, properties=None):
        self.nodes.setdefault(uuid, {"uuid": uuid}).update(properties or {})
        self.updates.append((uuid, dict(properties or {})))
        return uuid

    def get_node(self, uuid):
        return self.nodes.get(uuid)

    def query_edges_from(self, uuid):
        return [e for e in self.edges if e["source"] == uuid]

    def add_edge(self, source, target, relation, **kw):
        # MERGE semantics: dedupe on (source, target, relation).
        for e in self.edges:
            if (e["source"], e["target"], e["relation"]) == (source, target, relation):
                return e.get("id")
        self._eid += 1
        eid = f"edge{self._eid}"
        self.edges.append(
            {"id": eid, "source": source, "target": target, "relation": relation}
        )
        self.writes.append(("add_edge", source, target, relation))
        return eid

    def delete_edge(self, edge_uuid):
        self.edges = [e for e in self.edges if e.get("id") != edge_uuid]
        self.writes.append(("delete_edge", edge_uuid))
        return True

    def delete_edges_between(self, source, target, relation):
        before = len(self.edges)
        self.edges = [
            e
            for e in self.edges
            if not (
                e["source"] == source
                and e["target"] == target
                and e["relation"] == relation
            )
        ]
        self.writes.append(("delete_edges_between", source, target, relation))
        return before - len(self.edges)


def _run(hcg):
    build_type_correction_handler(config=MaintenanceConfig(), hcg=hcg)()


def _parents(hcg, member):
    return [
        edge["target"]
        for edge in hcg.edges
        if edge["source"] == member and edge["relation"] == "IS_A"
    ]


def test_evicts_part_from_its_same_type_whole():
    """tusk PART_OF narwhal, both in `marine_mammal` -> tusk is evicted, narwhal stays."""
    hcg = FakeHCG(
        nodes=[
            {"uuid": "narwhal", "type": "marine_mammal"},
            {"uuid": "tusk", "type": "marine_mammal"},
            {"uuid": "dolphin", "type": "marine_mammal"},  # peer, no anti-link edge
        ],
        edges=[
            {"id": "r1", "source": "tusk", "target": "narwhal", "relation": "PART_OF"}
        ],
        memberships={
            "narwhal": "marine_mammal",
            "tusk": "marine_mammal",
            "dolphin": "marine_mammal",
        },
    )
    _run(hcg)
    # the part (source of PART_OF) returns to the junk-drawer: its single upward
    # IS_A membership edge now points at the entity realm root (no type_uuid stamp)
    assert any(
        e["source"] == "tusk"
        and e["target"] == _ENTITY_UUID
        and e["relation"] == "IS_A"
        for e in hcg.edges
    )
    # the whole, and an unrelated peer, are untouched (no eviction edge)
    assert hcg.nodes["narwhal"]["type"] == "marine_mammal"
    assert hcg.nodes["dolphin"]["type"] == "marine_mammal"
    assert _parents(hcg, "narwhal") == [_parent_uuid("marine_mammal")]
    assert _parents(hcg, "dolphin") == [_parent_uuid("marine_mammal")]


def test_evicts_product_target_for_production_relation():
    """oak PRODUCES acorn, both `flora` -> the product (target) is evicted."""
    hcg = FakeHCG(
        nodes=[{"uuid": "oak", "type": "flora"}, {"uuid": "acorn", "type": "flora"}],
        edges=[
            {"id": "r1", "source": "oak", "target": "acorn", "relation": "PRODUCES"}
        ],
        memberships={"oak": "flora", "acorn": "flora"},
    )
    _run(hcg)
    # the product (target of PRODUCES) is evicted: its IS_A edge now points at the
    # entity realm root.
    assert any(
        e["source"] == "acorn"
        and e["target"] == _ENTITY_UUID
        and e["relation"] == "IS_A"
        for e in hcg.edges
    )
    assert hcg.nodes["oak"]["type"] == "flora"  # the producer stays
    assert _parents(hcg, "oak") == [_parent_uuid("flora")]


def test_no_eviction_across_different_types():
    """A PART_OF spanning two DIFFERENT types is not an intra-type error."""
    hcg = FakeHCG(
        nodes=[
            {"uuid": "tusk", "type": "animal_part"},
            {"uuid": "narwhal", "type": "marine_mammal"},
        ],
        edges=[
            {"id": "r1", "source": "tusk", "target": "narwhal", "relation": "PART_OF"}
        ],
        memberships={"tusk": "animal_part", "narwhal": "marine_mammal"},
    )
    _run(hcg)
    assert hcg.writes == []  # no eviction edge written
    assert hcg.nodes["tusk"]["type"] == "animal_part"


def test_no_eviction_for_base_types():
    """Two junk-drawer entities linked by PART_OF are skipped (base type)."""
    hcg = FakeHCG(
        nodes=[{"uuid": "a", "type": "entity"}, {"uuid": "b", "type": "entity"}],
        edges=[{"id": "r1", "source": "a", "target": "b", "relation": "PART_OF"}],
        memberships={"a": "entity", "b": "entity"},
    )
    _run(hcg)
    assert hcg.writes == []  # no eviction edge written


def test_no_eviction_for_underscore_cognition_root():
    """The underscore-namespaced cognition root (_cognition) is a base type too
    (seeder fold 54b49d2) -> members under it are skipped, not corrected."""
    hcg = FakeHCG(
        nodes=[
            {"uuid": "a", "type": "_cognition"},
            {"uuid": "b", "type": "_cognition"},
        ],
        edges=[{"id": "r1", "source": "a", "target": "b", "relation": "PART_OF"}],
        memberships={"a": "_cognition", "b": "_cognition"},
    )
    _run(hcg)
    assert hcg.writes == []  # no eviction edge written


def test_taxonomic_isa_edge_is_not_a_correction():
    """IS_A is taxonomy, not meronymy -> never triggers eviction."""
    hcg = FakeHCG(
        nodes=[{"uuid": "x", "type": "mammal"}, {"uuid": "y", "type": "mammal"}],
        edges=[{"id": "r1", "source": "x", "target": "y", "relation": "IS_A"}],
    )
    _run(hcg)
    assert hcg.writes == []  # no eviction edge written


@pytest.mark.parametrize(
    ("node_types", "actual_parents", "expected"),
    [
        (("alpha", "alpha"), ("beta", "alpha"), "beta"),
        (("alpha", "beta"), ("alpha", "alpha"), "entity"),
    ],
)
def test_actual_membership_controls_correction(node_types, actual_parents, expected):
    relation = {"id": "r1", "source": "part", "target": "whole", "relation": "PART_OF"}
    hcg = FakeHCG(
        nodes=[
            {"uuid": "part", "type": node_types[0]},
            {"uuid": "whole", "type": node_types[1]},
        ],
        edges=[relation],
        memberships={"part": actual_parents[0], "whole": actual_parents[1]},
    )
    _run(hcg)
    assert _parents(hcg, "part") == [_parent_uuid(expected)]
    assert _parents(hcg, "whole") == [_parent_uuid(actual_parents[1])]
    assert relation in hcg.edges


@pytest.mark.parametrize(
    ("part_parent", "expected"),
    [("alpha", "entity"), ("beta", "beta")],
)
def test_same_base_type_does_not_establish_same_refined_type(part_parent, expected):
    hcg = FakeHCG(
        nodes=[{"uuid": "part", "type": "entity"}, {"uuid": "whole", "type": "entity"}],
        edges=[
            {"id": "r1", "source": "part", "target": "whole", "relation": "PART_OF"}
        ],
        memberships={"part": part_parent, "whole": "alpha"},
    )
    _run(hcg)
    assert _parents(hcg, "part") == [_parent_uuid(expected)]
    assert _parents(hcg, "whole") == [_parent_uuid("alpha")]
    assert hcg.nodes["part"]["type"] == hcg.nodes["whole"]["type"] == "entity"


def test_membership_is_independent_of_bounded_relation_scan():
    relation = {"id": "r1", "source": "a", "target": "b", "relation": "PART_OF"}
    hcg = FakeHCG(
        nodes=[{"uuid": "a", "type": "alpha"}, {"uuid": "b", "type": "alpha"}],
        edges=[relation],
        memberships={"a": "alpha", "b": "alpha"},
    )
    # A limited relation scan may contain neither of the two membership edges.
    with patch.object(hcg, "list_all_edges", return_value=[relation]):
        _run(hcg)
    assert _parents(hcg, "a") == [_ENTITY_UUID]
    assert _parents(hcg, "b") == [_parent_uuid("alpha")]
    assert relation in hcg.edges


def test_missing_or_ambiguous_membership_cannot_establish_co_membership():
    hcg = FakeHCG(
        nodes=[
            {"uuid": "a", "type": "alpha"},
            {"uuid": "b", "type": "alpha"},
            {"uuid": "c", "type": "alpha"},
        ],
        edges=[
            {"id": "r1", "source": "a", "target": "b", "relation": "PART_OF"},
            {"id": "r2", "source": "c", "target": "b", "relation": "PART_OF"},
        ],
        memberships={"a": "alpha", "b": "alpha"},
    )
    hcg.edges.append(
        {"id": "ambiguous", "source": "a", "target": _ENTITY_UUID, "relation": "IS_A"}
    )
    _run(hcg)
    assert hcg.writes == []


def test_unchanged_second_pass_does_not_report_eviction():
    hcg = FakeHCG(
        nodes=[{"uuid": "a", "type": "alpha"}, {"uuid": "b", "type": "alpha"}],
        edges=[{"id": "r1", "source": "a", "target": "b", "relation": "PART_OF"}],
        memberships={"a": "alpha", "b": "alpha"},
    )
    with patch("sophia.maintenance.type_correction_handler.logger.info") as log:
        _run(hcg)
        assert log.call_count == 2
        log.reset_mock()
        after = list(hcg.edges)
        writes = list(hcg.writes)
        _run(hcg)
        log.assert_not_called()
    assert hcg.edges == after
    assert hcg.writes == writes


def test_unobserved_placement_does_not_report_eviction():
    hcg = FakeHCG(
        nodes=[{"uuid": "a", "type": "alpha"}, {"uuid": "b", "type": "alpha"}],
        edges=[{"id": "r1", "source": "a", "target": "b", "relation": "PART_OF"}],
        memberships={"a": "alpha", "b": "alpha"},
    )
    with (
        patch("sophia.maintenance.placement.reparent") as reparent,
        patch("sophia.maintenance.type_correction_handler.logger.info") as log,
    ):
        _run(hcg)
        reparent.assert_called_once()
        log.assert_not_called()
    assert _parents(hcg, "a") == [_parent_uuid("alpha")]


def test_candidate_with_changed_peer_membership_is_revalidated():
    hcg = FakeHCG(
        nodes=[{"uuid": "a", "type": "alpha"}, {"uuid": "b", "type": "alpha"}],
        edges=[{"id": "r1", "source": "a", "target": "b", "relation": "PART_OF"}],
        memberships={"a": "alpha", "b": "alpha"},
    )
    get_nodes_batch = hcg.get_nodes_batch

    def changed_membership(uuids):
        for edge in hcg.edges:
            if edge["id"] == "membership-b":
                edge["target"] = _ENTITY_UUID
        return get_nodes_batch(uuids)

    with patch.object(hcg, "get_nodes_batch", side_effect=changed_membership):
        _run(hcg)
    assert _parents(hcg, "a") == [_parent_uuid("alpha")]
    assert hcg.writes == []


@pytest.mark.parametrize("remove", [True, False])
def test_candidate_with_changed_structural_evidence_is_revalidated(remove):
    relation = {"id": "r1", "source": "a", "target": "b", "relation": "PART_OF"}
    hcg = FakeHCG(
        nodes=[{"uuid": "a", "type": "alpha"}, {"uuid": "b", "type": "alpha"}],
        edges=[relation],
        memberships={"a": "alpha", "b": "alpha"},
    )
    get_nodes_batch = hcg.get_nodes_batch

    def changed_relation(uuids):
        if remove:
            hcg.edges = [edge for edge in hcg.edges if edge["id"] != "r1"]
        else:
            hcg.edges = [
                dict(edge, relation="RELATED_TO") if edge["id"] == "r1" else edge
                for edge in hcg.edges
            ]
        return get_nodes_batch(uuids)

    with patch.object(hcg, "get_nodes_batch", side_effect=changed_relation):
        _run(hcg)
    assert _parents(hcg, "a") == [_parent_uuid("alpha")]
    assert hcg.writes == []
