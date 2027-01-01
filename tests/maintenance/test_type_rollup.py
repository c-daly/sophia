"""Tests for the type-level rollup handler (sophia#160)."""

from __future__ import annotations

from collections import Counter

import pytest

from sophia.maintenance.config import MaintenanceConfig
from sophia.maintenance.emergence_clustering import HierarchyNode
from sophia.maintenance.emergence_types import Member, NameResult
from sophia.maintenance.type_rollup_handler import (
    TypeRollupHandler,
    _is_rollup_candidate,
)


class FakeHCG:
    """In-memory type-def graph: nodes + reified IS_A edges, recording writes."""

    def __init__(self, type_defs, members=None, is_a=None, other_edges=None):
        # type_defs: list of {uuid,name,properties{type,ancestors}}
        self.nodes = {td["uuid"]: td for td in type_defs}
        for m in members or []:  # entity members carry a type_uuid
            self.nodes[m["uuid"]] = m
        # The seeder always creates the structural/realm roots; inject any not
        # explicitly provided so the rollup can resolve root parents by name
        # positionally (name -> real uuid), mirroring the live graph. Roots are
        # protected names, so they never become rollup candidates.
        for _rn in ("root", "node", "entity", "concept", "process", "cognition"):
            if not any(n.get("name") == _rn for n in self.nodes.values()):
                self.nodes[f"type_{_rn}"] = {
                    "uuid": f"type_{_rn}",
                    "name": _rn,
                    "properties": {"type": "type_definition"},
                }
        # edges: list of {id, source, target, relation}
        self.edges = list(is_a or []) + list(other_edges or [])
        self._eid = 0
        self.writes = []  # (op, *args)

    def get_all_type_definitions(self):
        # This fixture marks its catalog explicitly. The live tests obtain the
        # same catalog through incoming IS_A edges in Neo4j.
        return [
            n
            for n in self.nodes.values()
            if (n.get("properties") or {}).get("type") == "type_definition"
        ]

    def get_unique_is_a_parents(self, uuids):
        result = {}
        for key in uuids:
            edges = [e for e in self.query_edges_from(key) if e["relation"] == "IS_A"]
            if len(edges) == 1:
                result[key] = edges[0]["target"]
        return result

    def get_node(self, uuid):
        return self.nodes.get(uuid)

    def get_nodes_batch(self, uuids):
        return [self.nodes[u] for u in uuids if u in self.nodes]

    def list_all_edges(self, relation_type=None, limit=1000):
        return [
            e
            for e in self.edges
            if relation_type is None or e["relation"] == relation_type
        ]

    def query_edges_from(self, uuid):
        return [e for e in self.edges if e["source"] == uuid]

    def add_edge(self, source, target, relation, **kw):
        # MERGE semantics: dedupe on (source,target,relation)
        for e in self.edges:
            if (e["source"], e["target"], e["relation"]) == (source, target, relation):
                return e["id"]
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
        removed = before - len(self.edges)
        self.writes.append(("delete_edges_between", source, target, relation))
        return removed

    def update_node(self, uuid, properties=None):
        self.nodes.setdefault(uuid, {"uuid": uuid, "properties": {}})
        self.nodes[uuid].setdefault("properties", {}).update(properties or {})
        self.writes.append(("update_node", uuid, dict(properties or {})))
        return uuid


class FakeMilvus:
    def __init__(self, vectors):
        self.vectors = dict(vectors)
        self.models = {}
        self.reads = []

    def get_embedding(self, node_type, uuid):
        assert node_type == "Entity"
        self.reads.append(uuid)
        v = self.vectors.get(uuid)
        if v:
            return {
                "uuid": uuid,
                "embedding": v,
                "embedding_model": self.models.get(uuid, "m"),
            }
        return None


def _td(uuid, name, ancestors):
    return {
        "uuid": uuid,
        "name": name,
        "properties": {"type": "type_definition", "ancestors": ancestors},
    }


def _cfg():
    return MaintenanceConfig(rollup_sim_threshold=0.7)


def _handler(hcg, milvus, mint_calls=None, name_label="mathematics", parent=None):
    def name_fn(cluster, candidates, url, tok):
        return NameResult(
            label=name_label, description="", confidence=0.9, parent=parent
        )

    def mint_fn(
        cluster,
        name,
        *,
        hcg,
        milvus,
        source_cluster_id,
        parent_type_uuid,
        realm,
    ):
        uuid = f"type_{name.label}_super01"
        hcg.nodes[uuid] = {
            "uuid": uuid,
            "name": name.label,
            "properties": {"type": "type_definition"},
        }
        hcg.add_edge(uuid, parent_type_uuid, "IS_A")
        if mint_calls is not None:
            mint_calls.append((name.label, parent_type_uuid))
        return uuid

    return TypeRollupHandler(
        config=_cfg(),
        hcg=hcg,
        milvus=milvus,
        event_bus=None,
        hermes_url="http://h",
        token="t",
        name_fn=name_fn,
        mint_fn=mint_fn,
    )


# ------------------------------------------------- structural detection (#171)
# The foundry is structure-not-flags: add_node/the seeder never write an
# `is_type_definition` flag, so the predicate keys on the node `type` (set to
# "type_definition" by BOTH the seeder and type_minting) + the `type_` uuid
# prefix it already required.


def test_candidate_seeded_root_shape_detected():
    """A seeded domain root -- node type only, NO flag, NO ancestors -- is a
    type-def structurally (the #171 bug: it vanished under the flag filter)."""
    td = {
        "uuid": "type_object",
        "name": "object",
        "properties": {"type": "type_definition"},
    }
    assert _is_rollup_candidate(td)


def test_candidate_minted_type_shape_detected():
    """A minted type-def (node type + ancestors + name_history, no flag)."""
    td = {
        "uuid": "type_dog_ab12cd34",
        "name": "dog",
        "properties": {
            "type": "type_definition",
            "ancestors": ["root", "node", "entity"],
            "name_history": [{"name": "dog", "reason": "emergence"}],
        },
    }
    assert _is_rollup_candidate(td)


def test_candidate_is_label_agnostic():
    """Candidacy is purely structural now (positional rework): a type_-prefixed
    uuid + non-reserved name qualifies regardless of the node `type` label /
    properties (which `mint_type` will set to the realm, not "type_definition")."""
    for props in ({"type": "type_definition"}, {"type": "entity"}, {}):
        td = {"uuid": "type_location", "name": "location", "properties": props}
        assert _is_rollup_candidate(td), props


def test_candidate_accepts_opaque_uuid_positional_type():
    """Candidacy no longer keys on a `type_` uuid scheme. Records reaching this
    predicate come from get_all_type_definitions() -- i.e. they are already
    types POSITIONALLY (a node with incoming IS_A) -- so an opaque-uuid type
    qualifies. Only an empty uuid (or a reserved/protected name) is rejected."""
    opaque = {
        "uuid": "9be07f63-2f6a-4f8e-9c1d-0a1b2c3d4e5f",
        "name": "dog",
        "properties": {"type": "entity"},
    }
    assert _is_rollup_candidate(opaque)
    assert not _is_rollup_candidate({"uuid": "", "name": "x", "properties": {}})


def test_candidate_ignores_legacy_flag_and_missing_type():
    """A minted type qualifies with no `type` label and no legacy flag -- the
    type_ uuid + name is the structure (dev DBs are wiped/reseeded; no flags)."""
    td = {"uuid": "type_legacy", "name": "legacy", "properties": {}}
    assert _is_rollup_candidate(td)


def test_candidate_protected_and_reserved_exclusions_hold():
    """Seeded structural roots and reserved_ types stay excluded."""
    for name in ("root", "node", "entity", "concept", "cognition", "process"):
        td = {
            "uuid": f"type_{name}",
            "name": name,
            "properties": {"type": "type_definition"},
        }
        assert not _is_rollup_candidate(td), name
    reserved = {
        "uuid": "type_reserved_agent",
        "name": "reserved_agent",
        "properties": {"type": "type_definition"},
    }
    assert not _is_rollup_candidate(reserved)


def test_seeded_root_flows_through_load_type_layer():
    """End-to-end through the fake client: a seeded-shaped root (no flag, no
    ancestors) is part of the loaded type layer alongside minted types."""
    seeded = {
        "uuid": "type_object",
        "name": "object",
        "properties": {"type": "type_definition"},
    }
    minted = _td("type_dog_aa", "dog", ["root", "node", "entity"])
    hcg = FakeHCG([seeded, minted])
    milvus = FakeMilvus({"type_object": [1.0, 0.0], "type_dog_aa": [0.0, 1.0]})
    handler = _handler(hcg, milvus)
    rows = handler._load_type_layer()
    assert {r["uuid"] for r in rows} == {"type_object", "type_dog_aa"}
    assert milvus.reads == []


def test_tier1_lifts_explicit_subsumption(monkeypatch):
    """A HAS_PART member edge between two types lifts child under parent as IS_A."""
    import sophia.maintenance.type_rollup_handler as tr

    # two leaf types, each flat under entity; one entity member each
    tds = [
        _td("type_anatomy_aa", "anatomy", ["root", "node", "entity"]),
        _td("type_insect_part_bb", "insect part", ["root", "node", "entity"]),
    ]
    members = [
        {"uuid": "e1", "name": "bone", "properties": {}},
        {"uuid": "e2", "name": "wing", "properties": {}},
    ]
    # Membership is expressed by IS_A edges (positional, no type_uuid property).
    is_a_edges = [
        {"id": "m1", "source": "e1", "target": "type_anatomy_aa", "relation": "IS_A"},
        {
            "id": "m2",
            "source": "e2",
            "target": "type_insect_part_bb",
            "relation": "IS_A",
        },
    ]
    # The domain edge under scrutiny: e1 HAS_PART e2 => insect_part IS_A anatomy.
    other_edges = [{"id": "r1", "source": "e1", "target": "e2", "relation": "HAS_PART"}]
    hcg = FakeHCG(tds, members=members, is_a=is_a_edges, other_edges=other_edges)
    milvus = FakeMilvus(
        {"type_anatomy_aa": [1.0, 0.0], "type_insect_part_bb": [0.0, 1.0]}
    )
    monkeypatch.setattr(
        tr, "find_emergent_hierarchy_threshold", lambda *a, **k: []
    )  # tier 2 off
    _handler(hcg, milvus).run()
    # insect part (e2's type, the TARGET of HAS_PART) is the child of anatomy (e1's type)
    assert any(
        e["source"] == "type_insect_part_bb"
        and e["target"] == "type_anatomy_aa"
        and e["relation"] == "IS_A"
        for e in hcg.edges
    )


def _flat_math(*others):
    # Membership is represented only by edges. No ancestor snapshot is needed.
    hcg = FakeHCG([_td("a", "calculus", []), _td("b", "algebra", []), *others])
    for key in ("a", "b"):
        hcg.add_edge(key, "type_entity", "IS_A")
    hcg.writes.clear()
    return hcg, FakeMilvus({"a": [1.0, 0.0], "b": [0.9, 0.1]})


def test_default_rollup_does_not_request_vectors_or_naming():
    hcg, milvus = _flat_math()
    handler = _handler(hcg, milvus)
    handler._config = MaintenanceConfig()
    handler.run()
    assert milvus.reads == []
    assert not hcg.writes


def test_name_embedding_proposal_mints_once_then_leaves_both_subtrees_alone():
    hcg, milvus = _flat_math()
    minted = []
    handler = _handler(hcg, milvus, minted)
    handler.run()
    assert minted == [("mathematics", "type_entity")]
    assert sorted(milvus.reads) == ["a", "b"]
    parent = "type_mathematics_super01"
    assert hcg.get_unique_is_a_parents(["a", "b", parent]) == {
        "a": parent,
        "b": parent,
        parent: "type_entity",
    }
    # No ancestors property, even on the newly minted super. Re-running
    # should neither cluster these leaves nor move the super back and forth.
    milvus.reads.clear()
    hcg.writes.clear()
    for _ in range(3):
        _handler(hcg, milvus, minted).run()
    assert len(minted) == 1
    assert not milvus.reads
    assert not hcg.writes


@pytest.mark.parametrize("parent", [None, "other", "ambiguous"])
def test_a_missing_refined_or_ambiguous_parent_stays_out_of_residuals(parent):
    hcg, milvus = _flat_math(_td("other", "science", []))
    if parent != "ambiguous":
        hcg.delete_edges_between("a", "type_entity", "IS_A")
    if parent:
        hcg.add_edge("a", "other", "IS_A")
    hcg.writes.clear()
    _handler(hcg, milvus).run()
    assert not hcg.writes


@pytest.mark.parametrize("different", ["width", "model", "unknown", "absent"])
def test_only_compatible_embeddings_propose_groups(different):
    hcg, milvus = _flat_math()
    if different == "absent":
        del milvus.vectors["b"]
    elif different == "width":
        milvus.vectors["b"].append(0.0)
    else:
        milvus.models["b"] = different
    _handler(hcg, milvus).run()
    assert sorted(milvus.reads) == ["a", "b"]
    assert not hcg.writes


@pytest.mark.parametrize(
    "label", ["calculus", "  ALGEBRA ", "Concept", "_cognition", "_reserved_goal", ""]
)
def test_a_peer_or_protected_name_cannot_become_the_parent(label):
    hcg, milvus = _flat_math()
    minted = []
    _handler(hcg, milvus, minted, name_label=label).run()
    assert not minted
    assert not hcg.writes


@pytest.mark.parametrize("existing", ["mathematics", "Mathematics"])
def test_only_the_named_type_is_reused_even_with_a_closer_neighbor(existing):
    hcg, milvus = _flat_math(
        _td("cover", existing, []), _td("neighbor", "different", [])
    )
    hcg.add_edge("cover", "type_concept", "IS_A")
    hcg.add_edge("neighbor", "type_concept", "IS_A")
    milvus.vectors.update(cover=[0.0, 1.0], neighbor=[0.95, 0.05])
    minted = []
    _handler(hcg, milvus, minted, name_label="mathematics").run()
    assert not minted
    assert hcg.get_unique_is_a_parents(["a", "b", "cover", "neighbor"]) == {
        "a": "cover",
        "b": "cover",
        "cover": "type_concept",
        "neighbor": "type_concept",
    }


@pytest.mark.parametrize("parent", ["concept", "science"])
def test_supertype_grafts_under_named_realm_or_deeper_type(parent):
    hcg, milvus = _flat_math(_td("type_science", "science", []))
    hcg.add_edge("type_science", "type_concept", "IS_A")
    minted = []
    handler = _handler(hcg, milvus, minted, parent=parent)
    handler.run()
    assert minted == [("mathematics", "type_" + parent)]
    super_uuid = "type_mathematics_super01"
    assert hcg.get_unique_is_a_parents(["a", "b", super_uuid]) == {
        "a": super_uuid,
        "b": super_uuid,
        super_uuid: "type_" + parent,
    }


def test_cycle_is_recorded_as_ambiguous_not_minted_as_edge():
    """A reparent that would close an IS_A cycle records AMBIGUOUS_SUBSUMPTION
    instead of the (false) IS_A edge -- the 'misunderstood relationship' rule (#160)."""
    # b IS_A a already exists -> b is a descendant of a.
    tds = [
        _td("type_a_aa", "a", ["root", "node", "entity"]),
        _td("type_b_bb", "b", ["root", "node", "entity", "a"]),
    ]
    is_a = [
        {"id": "r1", "source": "type_b_bb", "target": "type_a_aa", "relation": "IS_A"}
    ]
    hcg = FakeHCG(tds, is_a=is_a)
    milvus = FakeMilvus({"type_a_aa": [1.0, 0.0], "type_b_bb": [0.9, 0.1]})
    h = _handler(hcg, milvus)
    h._load_type_layer()  # populates _type_uuids (run() does this before adjacency)
    h._build_is_a_adjacency()
    # Try to make b the parent of a -> would close the 2-cycle a->b->a.
    h._reparent_one("type_a_aa", "type_b_bb")
    # No cyclic IS_A edge a->b was created.
    assert not any(
        e["source"] == "type_a_aa"
        and e["target"] == "type_b_bb"
        and e["relation"] == "IS_A"
        for e in hcg.edges
    )
    # The pair is recorded as a misunderstood/ambiguous relationship (canonical order).
    lo, hi = sorted(("type_a_aa", "type_b_bb"))
    assert any(
        e["source"] == lo
        and e["target"] == hi
        and e["relation"] == "AMBIGUOUS_SUBSUMPTION"
        for e in hcg.edges
    )


def test_adjacency_ignores_instance_taxonomy():
    """_build_is_a_adjacency keeps only type-def<->type-def IS_A, so the cascade
    and cycle-check never walk into instance taxonomy (#160 Fix C)."""
    tds = [_td("type_x_aa", "x", ["root", "node", "entity"])]
    # one type-def IS_A and one instance-taxonomy IS_A (raw uuids, no type_ prefix)
    is_a = [
        {
            "id": "r1",
            "source": "type_x_aa",
            "target": "type_entity",
            "relation": "IS_A",
        },
        {
            "id": "r2",
            "source": "fish_inst",
            "target": "natural_resource_inst",
            "relation": "IS_A",
        },
    ]
    hcg = FakeHCG(tds, is_a=is_a)
    h = _handler(hcg, FakeMilvus({}))
    h._load_type_layer()  # populates _type_uuids (run() does this before adjacency)
    h._build_is_a_adjacency()
    assert h._children_of.get("type_entity") == ["type_x_aa"]
    assert "natural_resource_inst" not in h._children_of  # instance edge excluded


def test_reused_super_is_reparented_to_intended_parent(monkeypatch):
    """A super reused (by name) as a NESTED node must be re-parented to its
    intended parent, not left at its old position (#160 review must-fix)."""
    import sophia.maintenance.type_rollup_handler as tr

    # 'geometry' exists flat under entity; it will be reused as a nested super
    # under a freshly-minted 'mathematics'. 'trig'/'calculus' are leaves.
    tds = [
        _td("type_geometry_existing", "geometry", ["root", "node", "entity"]),
        _td("type_trig_aa", "trig", ["root", "node", "entity"]),
        _td("type_calculus_bb", "calculus", ["root", "node", "entity"]),
    ]
    hcg = FakeHCG(tds)
    milvus = FakeMilvus(
        {
            "type_geometry_existing": [0.5, 0.5],
            "type_trig_aa": [0.4, 0.6],
            "type_calculus_bb": [1.0, 0.0],
        }
    )

    def _m(uuid, name, vec):
        return Member(uuid, name, vec, Counter(), "type_definition", None, [], "m")

    for key in ("type_trig_aa", "type_calculus_bb", "type_geometry_existing"):
        hcg.add_edge(key, "type_entity", "IS_A")
    trig, calc = _m("type_trig_aa", "trig", [0.4, 0.6]), _m(
        "type_calculus_bb", "calculus", [1.0, 0.0]
    )
    top = HierarchyNode(
        members=[trig, calc],
        children=[
            HierarchyNode(  # internal -> will reuse 'geometry' by name
                members=[trig],
                children=[HierarchyNode(members=[trig])],
            ),
            HierarchyNode(members=[calc]),  # leaf
        ],
    )
    monkeypatch.setattr(tr, "find_emergent_hierarchy_threshold", lambda *a, **k: [top])

    def name_fn(cluster, candidates, url, tok):
        names = {m.name for m in cluster.members}
        label = "mathematics" if "calculus" in names else "geometry"
        return NameResult(label=label, description="", confidence=0.9)

    mint_calls = []

    def mint_fn(
        cluster,
        name,
        *,
        hcg,
        milvus,
        source_cluster_id,
        parent_type_uuid,
        realm,
    ):
        uuid = f"type_{name.label}_super01"
        hcg.nodes[uuid] = {
            "uuid": uuid,
            "name": name.label,
            "properties": {"type": "type_definition"},
        }
        hcg.add_edge(uuid, parent_type_uuid, "IS_A")
        mint_calls.append(name.label)
        return uuid

    TypeRollupHandler(
        config=_cfg(),
        hcg=hcg,
        milvus=milvus,
        event_bus=None,
        hermes_url="http://h",
        token="t",
        name_fn=name_fn,
        mint_fn=mint_fn,
    ).run()

    # only 'mathematics' minted; 'geometry' was reused, not duplicated
    assert mint_calls == ["mathematics"]
    math_uuid = "type_mathematics_super01"
    # the REUSED 'geometry' is now under 'mathematics' (not still under entity)
    assert any(
        e["source"] == "type_geometry_existing"
        and e["target"] == math_uuid
        and e["relation"] == "IS_A"
        for e in hcg.edges
    )
    # and trig sits under the reused geometry super
    assert any(
        e["source"] == "type_trig_aa"
        and e["target"] == "type_geometry_existing"
        and e["relation"] == "IS_A"
        for e in hcg.edges
    )


def test_reparent_drops_stale_is_a_even_without_edge_id():
    """A type must never end up with two IS_A parents. When the stale edge was
    persisted without an id/uuid, _current_is_a returns a parent but no edge
    handle; delete_edge(None) would silently no-op. _reparent_one must fall
    back to a (source, target, relation) delete so the old parent is removed
    before the new IS_A is added (greptile #161)."""
    tds = [_td("type_child_aa", "child", ["root", "node", "entity"])]
    # Pre-existing IS_A edge to an OLD parent, persisted WITHOUT an id.
    stale = [
        {"source": "type_child_aa", "target": "type_oldparent_xx", "relation": "IS_A"}
    ]
    hcg = FakeHCG(tds, is_a=stale)
    milvus = FakeMilvus({"type_child_aa": [1.0, 0.0]})
    handler = _handler(hcg, milvus)
    # Mirror what run() would build: the child sits under the old parent.
    handler._children_of = {"type_oldparent_xx": ["type_child_aa"]}
    handler._name_of = {"type_child_aa": "child"}

    handler._reparent_one("type_child_aa", "type_newparent_bb")

    is_a_targets = [
        e["target"]
        for e in hcg.edges
        if e["source"] == "type_child_aa" and e["relation"] == "IS_A"
    ]
    # Exactly one IS_A parent, and it is the new one (stale edge removed).
    assert is_a_targets == ["type_newparent_bb"]
    assert "type_oldparent_xx" not in is_a_targets
    # The id-less stale edge was removed via the triple-delete fallback.
    assert ("delete_edges_between", "type_child_aa", "type_oldparent_xx", "IS_A") in (
        hcg.writes
    )


def test_resolve_parent_accepts_covering_types_and_rejects_forbidden():
    """`_resolve_parent` grafts under the CLOSEST covering type Hermes names -- a
    realm root OR a deeper domain type-def -- so a super roots as near the cluster
    as possible ("create the group as close as you can to the cluster name"), NOT
    flat under a realm. It rejects only forbidden targets: `cognition` (reserved
    for metacognition), the pure structural roots, and names that do not resolve
    (#165 review: the earlier realm-root-only restriction was wrong)."""
    tds = [
        _td("type_concept", "concept", ["root", "node"]),  # seeded realm root
        _td("type_process", "process", ["root", "node"]),  # seeded realm root
        _td("type_cognition", "cognition", ["root", "node"]),  # reserved, NOT graftable
        _td(
            "type_mathematics", "mathematics", ["root", "node", "concept"]
        ),  # domain type
        _td(
            "type_metaschema", "metaschema", ["root", "node", "cognition"]
        ),  # under cognition -- NOT domain-rooted
    ]
    # Domain-rootedness is now read by walking IS_A edges (placement.realm_of),
    # not the stored `ancestors` property: wire each non-root type to its parent.
    is_a = [
        {
            "id": "i1",
            "source": "type_mathematics",
            "target": "type_concept",
            "relation": "IS_A",
        },
        {
            "id": "i2",
            "source": "type_metaschema",
            "target": "type_cognition",
            "relation": "IS_A",
        },
    ]
    hcg = FakeHCG(tds, is_a=is_a)
    handler = _handler(hcg, FakeMilvus({}))
    handler._uuid_by_name = {
        "concept": "type_concept",
        "process": "type_process",
        "cognition": "type_cognition",
        "mathematics": "type_mathematics",
        "metaschema": "type_metaschema",
    }
    # Realm/protected roots resolve positionally via the canonical root map
    # (name -> real uuid), built from the full type layer in run().
    handler._root_uuid_by_name = {
        "concept": "type_concept",
        "process": "type_process",
        "cognition": "type_cognition",
        "entity": "type_entity",
    }

    # Realm roots resolve to their canonical seeded uuid + ancestors.
    assert handler._resolve_parent("concept") == "type_concept"
    assert handler._resolve_parent("process") == "type_process"
    # A DEEPER domain type Hermes names as the closest cover resolves to that
    # type-def -- the whole point: graft close, not flat under a realm.
    assert handler._resolve_parent("mathematics") == "type_mathematics"
    # Casing / whitespace from the LLM does not bypass resolution.
    assert handler._resolve_parent("  Mathematics ") == "type_mathematics"
    assert handler._resolve_parent("Concept") == "type_concept"

    # Forbidden: `cognition` is reserved for metacognition, not domain rollup --
    # rejected even though the node exists.
    assert handler._resolve_parent("cognition") is None
    # Forbidden: a type under the `cognition` subtree is NOT domain-rooted, so a
    # domain super must never graft into the metacognitive realm.
    assert handler._resolve_parent("metaschema") is None
    # Forbidden: pure structural roots are never domain parents.
    assert handler._resolve_parent("root") is None
    assert handler._resolve_parent("node") is None
    # Unresolvable domain name / empty -> None (degrade to the entity default).
    assert handler._resolve_parent("nonexistent_type") is None
    assert handler._resolve_parent("") is None
    assert handler._resolve_parent(None) is None


def test_resolve_parent_ignores_shadowing_domain_type():
    """A realm root must resolve to its canonical seeded uuid even when a
    case-variant domain type-def ("Concept") shadows the lowercased realm key in
    the name->uuid map. `_resolve_parent` must return the seeded `type_concept`
    root, never the foreign domain uuid -- otherwise a top-level super-type would
    be grafted under an arbitrary domain type (adversarial review of #165
    gemini@648: validate the resolved uuid, not just the suggested name)."""
    tds = [
        _td("type_concept", "concept", ["root", "node"]),  # canonical seeded root
        _td("type_process", "process", ["root", "node"]),  # canonical seeded root
        # A capitalized domain type-def that the case-sensitive candidate filter
        # admits; run() then keys it under the lowercased "concept" slot.
        _td("type_concept_shadow01", "Concept", ["root", "node", "entity"]),
    ]
    hcg = FakeHCG(tds)
    handler = _handler(hcg, FakeMilvus({}))
    # The candidate map (deeper types) can be shadowed by a case-variant
    # "Concept"; realm roots, however, resolve via the canonical positional root
    # map (`_root_uuid_by_name`, built from the full type layer), so the shadow
    # in `_uuid_by_name` can never win for a realm root.
    handler._uuid_by_name = {
        "concept": "type_concept_shadow01",  # shadow owns the realm key HERE
        "process": "type_process",
    }
    handler._root_uuid_by_name = {
        "concept": "type_concept",  # canonical seeded root wins
        "process": "type_process",
    }
    assert handler._resolve_parent("concept") == "type_concept"
    assert handler._resolve_parent("process") == "type_process"


def test_accreted_content_node_cannot_shadow_protected_root_in_root_uuid_by_name():
    """An accreted content node named 'entity' must not overwrite the seeded
    realm-root uuid in _root_uuid_by_name / _entity_root_uuid.

    In the original last-wins dict comprehension, if get_all_type_definitions()
    returned the content node AFTER the seeded root, the content node's uuid
    would win, causing every domain graft to land under the wrong parent.

    The fix: for protected root names, the candidate with the fewest ancestors
    (i.e. structurally highest -- the seeded root) always wins, regardless of
    iteration order.
    """
    # Seeded entity root: no ancestors (typical seeded root shape).
    seeded_entity = {
        "uuid": "type_entity_seeded",
        "name": "entity",
        "properties": {"type": "type_definition"},  # no 'ancestors' key
    }
    # Accreted content node that shares the protected name "entity".
    # It sits deeper: ancestors = ["root", "node", "entity", "thing"].
    accreted_entity = {
        "uuid": "accreted_entity_node",
        "name": "entity",
        "properties": {
            "type": "type_definition",
            "ancestors": ["root", "node", "entity", "thing"],
        },
    }
    # Build with accreted node listed LAST so last-wins would give the wrong uuid.
    tds = [seeded_entity, accreted_entity]
    hcg = FakeHCG(tds)
    handler = _handler(hcg, FakeMilvus({}))
    handler._load_type_layer()

    # The seeded root (zero ancestors depth) must win the "entity" slot.
    assert (
        handler._root_uuid_by_name.get("entity") == "type_entity_seeded"
    ), "_root_uuid_by_name['entity'] was shadowed by the accreted content node"
    # _entity_root_uuid is derived directly from _root_uuid_by_name in run();
    # set it the same way to verify the derivation produces the right uuid.
    from sophia.maintenance.type_rollup_handler import _BASE_TYPE

    entity_uuid = handler._root_uuid_by_name.get(_BASE_TYPE)
    assert (
        entity_uuid == "type_entity_seeded"
    ), "_entity_root_uuid would resolve to the wrong (accreted) node"


# ---------------------------------------------------------------------------
# Tests for edge-based _type_uuid_map (#209)
# ---------------------------------------------------------------------------


def test_type_uuid_map_uses_is_a_edge_not_type_uuid_property():
    """_type_uuid_map must return the IS_A-edge TARGET, not a type_uuid property.

    On a positional/reseeded graph there is no `type_uuid` property; the IS_A
    edge is the sole membership fact (placement.py L198, #209).
    """
    # Two type-defs (so the rollup doesn't short-circuit at len(rows) < 2).
    tds = [
        {"uuid": "type_animal", "name": "animal", "properties": {}},
        {"uuid": "type_plant", "name": "plant", "properties": {}},
    ]
    # Two member nodes: explicitly no `type_uuid` property, membership only via
    # IS_A edge.
    is_a_edges = [
        {
            "id": "e1",
            "source": "member_dog",
            "target": "type_animal",
            "relation": "IS_A",
        },
        {
            "id": "e2",
            "source": "member_oak",
            "target": "type_plant",
            "relation": "IS_A",
        },
    ]
    # Members live in the FakeHCG node map so get_nodes_batch (unused now) would
    # find them, but we do NOT give them a `type_uuid` property.
    members = [
        {"uuid": "member_dog", "name": "dog", "properties": {}},
        {"uuid": "member_oak", "name": "oak", "properties": {}},
    ]
    hcg = FakeHCG(tds, members=members, is_a=is_a_edges)
    handler = _handler(hcg, FakeMilvus({}))
    handler._load_type_layer()
    # _protected_root_uuids must be populated before calling _type_uuid_map.
    handler._protected_root_uuids = frozenset(
        handler._root_uuid_by_name.get(n, "")
        for n in ("root", "node", "entity", "concept", "process", "cognition")
    )

    result = handler._type_uuid_map(["member_dog", "member_oak"])

    assert (
        result["member_dog"] == "type_animal"
    ), "_type_uuid_map should return IS_A edge target, got %r" % result.get(
        "member_dog"
    )
    assert (
        result["member_oak"] == "type_plant"
    ), "_type_uuid_map should return IS_A edge target, got %r" % result.get(
        "member_oak"
    )


def test_type_uuid_map_ignores_type_uuid_property():
    """Even if a stale `type_uuid` property is present, _type_uuid_map must use
    the IS_A edge target, not the property value.  The property is a relic of
    pre-positional graphs; trusting it causes the rollup to no-op on reseeded
    graphs where edges and properties disagree.
    """
    tds = [
        {"uuid": "type_animal", "name": "animal", "properties": {}},
        {"uuid": "type_stale", "name": "stale_type", "properties": {}},
    ]
    is_a_edges = [
        # Correct IS_A edge points at type_animal.
        {
            "id": "e1",
            "source": "member_dog",
            "target": "type_animal",
            "relation": "IS_A",
        },
    ]
    members = [
        # Stale property points at type_stale -- should be ignored.
        {
            "uuid": "member_dog",
            "name": "dog",
            "properties": {"type_uuid": "type_stale"},
        },
    ]
    hcg = FakeHCG(tds, members=members, is_a=is_a_edges)
    handler = _handler(hcg, FakeMilvus({}))
    handler._load_type_layer()
    handler._protected_root_uuids = frozenset(
        handler._root_uuid_by_name.get(n, "")
        for n in ("root", "node", "entity", "concept", "process", "cognition")
    )

    result = handler._type_uuid_map(["member_dog"])

    assert (
        result["member_dog"] == "type_animal"
    ), "_type_uuid_map used type_uuid property instead of IS_A edge target"


def test_type_uuid_map_returns_empty_for_node_with_no_is_a_edge():
    """A node with no IS_A edge should not appear in the result dict."""
    tds = [
        {"uuid": "type_animal", "name": "animal", "properties": {}},
        {"uuid": "type_plant", "name": "plant", "properties": {}},
    ]
    members = [{"uuid": "member_orphan", "name": "orphan", "properties": {}}]
    hcg = FakeHCG(tds, members=members, is_a=[])
    handler = _handler(hcg, FakeMilvus({}))
    handler._load_type_layer()
    handler._protected_root_uuids = frozenset()

    result = handler._type_uuid_map(["member_orphan"])

    assert (
        "member_orphan" not in result
    ), "Orphan node (no IS_A edge) should not appear in _type_uuid_map result"


def test_type_uuid_map_prefers_non_root_target_on_multiple_is_a():
    """When a node has multiple IS_A edges, the non-protected-root target is
    preferred so that realm-root membership doesn't mask the node's type identity.
    """
    tds = [
        {"uuid": "type_animal", "name": "animal", "properties": {}},
        {"uuid": "type_plant", "name": "plant", "properties": {}},
    ]
    members = [{"uuid": "member_dog", "name": "dog", "properties": {}}]
    # Two IS_A edges: one to `entity` (a protected root), one to `type_animal`.
    is_a_edges = [
        {
            "id": "e1",
            "source": "member_dog",
            "target": "type_entity",
            "relation": "IS_A",
        },
        {
            "id": "e2",
            "source": "member_dog",
            "target": "type_animal",
            "relation": "IS_A",
        },
    ]
    hcg = FakeHCG(tds, members=members, is_a=is_a_edges)
    handler = _handler(hcg, FakeMilvus({}))
    handler._load_type_layer()
    # Mark type_entity as a protected root (it was auto-injected by FakeHCG).
    handler._protected_root_uuids = frozenset({"type_entity"})

    result = handler._type_uuid_map(["member_dog"])

    assert (
        result["member_dog"] == "type_animal"
    ), "Should prefer non-root IS_A target over protected realm root"
