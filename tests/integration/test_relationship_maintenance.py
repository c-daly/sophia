"""Relationship invariants over an explicitly marked, disposable Neo4j."""

from concurrent.futures import ThreadPoolExecutor
import os
from threading import Barrier
from uuid import uuid4

import pytest

from sophia.hcg_client import HCGClient
from sophia.hcg_client.relationships import (
    Evidence,
    HierarchyCycle,
    Relationship,
    Relationships,
    StaleRelationship,
)
from sophia.maintenance import placement
from sophia.maintenance.config import MaintenanceConfig
from sophia.maintenance.type_correction_handler import TypeCorrectionHandler
from sophia.maintenance.type_rollup_handler import TypeRollupHandler

pytestmark = pytest.mark.integration


@pytest.fixture
def graph(isolated_life):
    _, life = isolated_life
    hcg = HCGClient(
        neo4j_uri=os.environ["SOPHIA_EXPERIENCE_TEST_URI"],
        neo4j_username=os.environ["SOPHIA_EXPERIENCE_TEST_USER"],
        neo4j_password=os.environ["SOPHIA_EXPERIENCE_TEST_PASSWORD"],
    )
    ids = []

    def make(*names):
        result = []
        for name in names:
            result.append(hcg.add_node(name=name, node_type="entity", source="test"))
        ids.extend(result)
        return result

    try:
        yield hcg, life, make
    finally:
        hcg._execute_query(
            """
            MATCH (n:Node) WHERE n.source IN $ids OR n.target IN $ids
            MATCH (c:SophiaRelationshipChange {edge:n.uuid})
            DETACH DELETE c
            """,
            {"ids": ids},
        )
        for key in reversed(ids):
            hcg.delete_node(key)
        hcg.close()


def isa(source, target):
    return Relationship(source, "IS_A", target)


@pytest.mark.parametrize("reverse", [False, True])
def test_independent_memberships_and_support_survive_edit_and_revival(graph, reverse):
    h, life, make = graph
    subject, car, auto, machine, record = make(
        "Ford sedan", "car", "automobile", "machine", "inspection"
    )
    keys = {}
    supports = {}
    for parent in ([auto, car] if reverse else [car, auto]):
        keys[parent] = h.add_edge(
            subject, parent, "IS_A", properties={"confidence": 0.74}
        )
        supports[parent] = h.add_edge(record, keys[parent], "SUPPORTS")
    placement.reparent(subject, machine, hcg=h, children_of={}, placed_by="name_reuse")
    assert h.get_ancestors(subject) == {car, auto, machine}
    assert h.get_unique_is_a_parents([subject]) == {}
    direct = h.get_is_a_edges([subject])[subject]
    assert direct[car] == keys[car] and direct[auto] == keys[auto]
    assert h.get_node(subject)["type"] == "entity"
    assert all(
        h.get_edge(key)["properties"]["confidence"] == 0.74 for key in keys.values()
    )

    edits = h.relationships
    claim = isa(subject, auto)
    inspected = edits.read(claim)
    objection = Evidence("counterexample", "experiment")
    assert edits.apply(
        claim, "challenge", objection, expected=inspected, life_id=life
    ).changed
    assert not edits.apply(
        claim, "challenge", objection, expected=inspected, life_id=life
    ).changed
    assert set(h.get_is_a_edges([subject])[subject]) == {car, auto, machine}
    with pytest.raises(StaleRelationship):
        edits.apply(
            claim, "withdraw", Evidence("correction", "stale"), expected=inspected
        )
    inspected = edits.read(claim)
    edits.apply(
        claim,
        "withdraw",
        Evidence("correction", "fresh"),
        expected=inspected,
        life_id=life,
    )
    assert h.get_edge(keys[auto])["withdrawn"]
    assert h.get_edge(supports[auto])["target"] == keys[auto]
    assert h.get_ancestors(subject) == {car, machine}
    assert auto not in {row["uuid"] for row in h.get_all_type_definitions()}
    assert h.get_members_of_type(auto) == []
    assert auto not in {e["target"] for e in h.query_edges_from(subject)}
    assert auto not in {e["target"] for e in h.list_all_edges(source_uuid=subject)}
    assert auto not in {e["target"] for e in h.get_subgraph([subject, auto])["edges"]}
    assert auto not in {n["uuid"] for n in h.query_neighbors(subject)}
    assert h.get_graph_stats()
    with pytest.raises(StaleRelationship, match="fresh evidence"):
        edits.apply(claim, "assert", Evidence("name_reuse"))
    assert not placement.reparent(
        subject, auto, hcg=h, children_of={}, placed_by="name_reuse"
    )
    assert h.get_edge(keys[auto])["withdrawn"]
    revived = edits.apply(
        claim, "assert", Evidence("confirmed", "new-source"), life_id=life
    )
    assert revived.edge == keys[auto]
    assert h.get_edge(supports[auto])["target"] == revived.edge
    assert h.get_edge(revived.edge)["properties"]["confidence"] == 0.74
    assert h.get_is_a_edges([subject])[subject] == direct
    assert [e.operation for e in edits.history(revived.edge)] == [
        "challenge",
        "withdraw",
        "assert",
    ]


def test_branch_edits_are_local_and_cycle_guard_checks_every_path(graph):
    h, _, make = graph
    a, b, c, d, e, f, root = make(
        "first", "second", "car", "automobile", "vehicle", "machine", "entity"
    )
    for child, parent in ((a, c), (a, d), (b, c), (c, e), (d, e), (e, root), (f, root)):
        h.add_edge(child, parent, "IS_A")
    before = h.get_is_a_edges([a, b])
    placement.reparent(d, f, hcg=h, children_of={}, placed_by="parent_resolution")
    assert h.get_is_a_edges([a, b]) == before
    assert h.get_ancestors(a) == {c, d, e, f, root}
    assert h.get_ancestors(b) == {c, e, root}
    assert placement.realm_of(a, hcg=h) == "entity"
    rows = {r["uuid"]: r for r in h.get_type_summaries()}
    assert rows[d]["parents"] == ["machine", "vehicle"]
    assert rows[d]["parent"] is None
    assert rows[c]["parents"] == ["vehicle"] and rows[c]["parent"] == "vehicle"
    for source, target in ((f, a), (e, c), (b, b)):
        with pytest.raises(HierarchyCycle):
            h.relationships.apply(isa(source, target), "assert", Evidence("test"))
    assert h.get_is_a_edges([a, b]) == before


def test_rollup_preserves_part_of_without_inventing_subsumption(graph):
    h, _, make = graph
    tooth, tusk, mammal, whale, root = make(
        "tooth", "tusk", "mammal", "narwhal", "entity"
    )
    for child, parent in (
        (tusk, tooth),
        (whale, mammal),
        (mammal, root),
        (tooth, root),
    ):
        h.add_edge(child, parent, "IS_A")
    fact = h.add_edge(tusk, whale, "PART_OF")
    before = h.get_is_a_edges([tusk, tooth, mammal, whale])
    TypeRollupHandler(
        config=MaintenanceConfig(),
        hcg=h,
        milvus=None,
        event_bus=None,
        name_fn=None,
        mint_fn=None,
        hermes_url="",
        token="",
    ).run()
    assert h.get_is_a_edges([tusk, tooth, mammal, whale]) == before
    assert h.get_edge(fact)["target"] == whale
    assert mammal not in h.get_ancestors(tooth)


def test_rollback_and_explicit_replacement(graph, monkeypatch):
    h, life, make = graph
    a, b, c, d = make("leaf", "entity", "car", "registered")
    parked = h.add_edge(a, b, "IS_A", properties={"placed_by": "root_fallback"})
    other = h.add_edge(a, d, "IS_A")
    inspected = h.get_edge(parked)
    operation = h.relationships
    record = Relationships._record

    def fail_after_write(self, change, life_id):
        record(self, change, life_id)
        if change.operation == "assert":
            raise RuntimeError("injected rollback")

    with monkeypatch.context() as context:
        context.setattr(Relationships, "_record", fail_after_write)
        with pytest.raises(RuntimeError, match="rollback"):
            operation.apply(
                isa(a, c), "assert", Evidence("test"), replace=inspected, life_id=life
            )
    assert operation.pending(life) == []
    assert operation.read(isa(a, c)) is None
    assert h.get_edge(parked) == inspected
    assert h.get_is_a_edges([a])[a] == {b: parked, d: other}
    placement.reparent(
        a, c, hcg=h, children_of={}, placed_by="name_reuse", parking_root=b
    )
    assert h.get_edge(parked)["withdrawn"]
    assert set(h.get_is_a_edges([a])[a]) == {c, d}
    assert h.get_is_a_edges([a])[a][d] == other


def test_concurrent_cross_branch_grafts_cannot_close_a_cycle(graph):
    h, _, make = graph
    a, b, c, d = make("a", "b", "c", "d")
    h.add_edge(b, c, "IS_A")
    h.add_edge(d, a, "IS_A")
    ready = Barrier(2)

    def graft(endpoints):
        ready.wait(timeout=10)
        try:
            return h.relationships.apply(
                isa(*endpoints), "assert", Evidence("test")
            ).changed
        except HierarchyCycle:
            return False

    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(graft, [(a, b), (c, d)])) == [False, True]
    assert not (a in h.get_ancestors(c) and c in h.get_ancestors(a))


def test_non_taxonomic_challenge_never_calls_for_a_parent(graph):
    h, life, make = graph
    a, b = make("primary", "secondary")
    links = h.relationships
    claim = Relationship(a, "PART_OF", b)
    key = links.apply(
        claim, "assert", Evidence("observation", str(uuid4())), life_id=life
    ).edge
    links.apply(
        claim,
        "challenge",
        Evidence("observation", str(uuid4())),
        expected=h.get_edge(key),
        life_id=life,
    )
    assert [c.operation for c in links.pending(life)] == ["assert", "challenge"]
    assert h.query_edges_from(a)[0]["target"] == b
    assert h.get_ancestors(a) == set()


def test_structural_objection_is_exact_and_cannot_vote_for_itself(graph):
    h, _, make = graph
    part, whole, gear, machine, device = make(
        "cog", "clock", "gear", "machine", "device"
    )
    part_gear = h.add_edge(part, gear, "IS_A")
    shared = h.add_edge(part, machine, "IS_A")
    h.add_edge(whole, machine, "IS_A")
    h.add_edge(whole, device, "IS_A")
    reason = h.add_edge(part, whole, "PART_OF")
    base = h.get_edge(shared)["properties"]
    before = h.get_is_a_edges([part, whole])
    correction = TypeCorrectionHandler(config=MaintenanceConfig(), hcg=h)
    correction.run()
    correction.run()
    assert h.get_is_a_edges([part, whole]) == before
    assert not h.relationships.history(part_gear)
    (objection,) = h.relationships.history(shared)
    assert objection.operation == "challenge"
    assert objection.evidence.trigger == (part, "PART_OF", whole, reason)
    assert h.get_edge(shared)["properties"] == base


def test_identical_reports_in_concurrent_jobs_admit_one_occurrence(graph):
    h, life, make = graph
    child, parent = make("bin", "container")
    ready = Barrier(2)
    cause = Evidence("direct_report", origin=str(uuid4()))

    def submit(_):
        ready.wait(timeout=10)
        return h.relationships.apply(isa(child, parent), "assert", cause, life_id=life)

    with ThreadPoolExecutor(2) as pool:
        one, two = pool.map(submit, range(2))
    assert one.edge == two.edge and one.changed != two.changed
    assert len(h.relationships.history(one.edge)) == 1
    assert len(h.relationships.pending(life)) == 1


def test_corruption_blocks_only_the_damaged_pair_and_complete_traversal(graph):
    h, _, make = graph
    a, b, c = make("sedan", "car", "machine")
    h.add_edge(a, b, "IS_A")
    valid = h.add_edge(a, c, "IS_A")
    duplicate = str(uuid4())
    h._execute_query(
        """
        MATCH (s:Node {uuid:$source}), (t:Node {uuid:$target})
        CREATE (e:Node {uuid:$duplicate, type:'edge', relation:'IS_A', source:$source, target:$target})
        CREATE (e)-[:FROM]->(s), (e)-[:TO]->(t)
        """,
        dict(source=a, target=b, duplicate=duplicate),
    )
    assert h.get_is_a_edges([a]) == {a: {c: valid}}
    assert h.get_unique_is_a_parents([a]) == {}
    with pytest.raises(StaleRelationship):
        h.relationships.read(isa(a, b))
    with pytest.raises(RuntimeError, match="Inconsistent"):
        h.get_ancestors(a)
    h._execute_query(
        "MATCH (e:Node {uuid:$id})-[r:FROM]->() DELETE r", {"id": duplicate}
    )
    with pytest.raises(RuntimeError, match="Inconsistent"):
        h.get_ancestors(a)
    h.delete_edge(duplicate)
    assert h.get_ancestors(a) == {b, c}
