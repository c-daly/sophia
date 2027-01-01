"""Real type placement over isolated stores, using controlled naming responses.

Requires R1_LIVE=1 and a marked disposable graph. The labels, outlier and
embeddings are supplied to test placement, reuse and repeatability.
"""

from __future__ import annotations

from collections import Counter
import os

import httpx
import pytest

from sophia.maintenance.config import MaintenanceConfig
from sophia.maintenance.emergence_handler import (
    build_emergence_handler,
    load_type_members,
)
from sophia.maintenance.type_rollup_handler import build_type_rollup_handler

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(os.getenv("R1_LIVE") != "1", reason="Requires R1_LIVE=1"),
]

DIM = int(os.getenv("LOGOS_EMBEDDING_DIM", "384"))
MODEL = "controlled"


def vector(*values):
    return [*values, *([0.0] * (DIM - len(values)))]


@pytest.fixture
def graph(embedding_stores, monkeypatch):
    """A rollup walks the entire graph, so require an empty marked database."""
    hcg, sync = embedding_stores
    marker = os.getenv("SOPHIA_EXPERIENCE_TEST_MARKER")
    if not marker:
        pytest.skip("Requires a marked disposable graph")
    with hcg.driver.session(database="neo4j") as session:
        assert (
            session.run(
                "MATCH (n:SophiaExperienceTestMarker {id:$id}) RETURN count(n)",
                id=marker,
            ).single()[0]
            == 1
        )
        assert session.run("MATCH (n:Node) RETURN count(n)").single()[0] == 0

    created = []
    add = hcg.add_node

    def remember(*args, **kwargs):
        key = add(*args, **kwargs)
        created.append(key)
        return key

    monkeypatch.setattr(hcg, "add_node", remember)
    root = hcg.add_node(name="entity", node_type="type_definition")
    try:
        yield hcg, sync, root
    finally:
        for key in reversed(created):
            hcg.delete_node(key)


def handlers(hcg, sync, **kwargs):
    options = dict(
        config=MaintenanceConfig(variance_threshold=0.05, **kwargs),
        hcg=hcg,
        milvus=sync,
        event_bus=None,
        hermes_url="http://hermes",
        token="",
    )
    return build_emergence_handler(**options), build_type_rollup_handler(**options)


@pytest.mark.parametrize("reuse", [False, True])
def test_emergence_and_rollup_are_stable_after_three_more_passes(
    graph, monkeypatch, reuse
):
    hcg, sync, root = graph
    groups = {
        "bird": ["tern", "owl", "crow", "outlier"],
        "fish": ["cod", "ray", "tuna"],
    }
    # Orthogonal member groups. Only the type *names* provide a close pair.
    names = {
        "bird": vector(0, 0, 1),
        "fish": vector(0, 0, 0.95, 0.05),
        "animal": vector(0, 0, 0, 0, 1),
    }
    rows, ids = [], {}
    for i, members in enumerate(groups.values()):
        for name in members:
            key = ids[name] = hcg.add_node(name=name, node_type="entity")
            hcg.add_edge(key, root, "IS_A")
            rows.append({"uuid": key, "embedding": vector(1 - i, i), "model": MODEL})
    sync.batch_upsert_embeddings("Entity", rows)
    encoded = []

    def post(url, *, json, **kwargs):
        if url.endswith("/embed_text"):
            encoded.append(json["text"])
            data = {"embedding": names[json["text"]], "dimension": DIM, "model": MODEL}
        elif url.endswith("/type-cluster"):
            seen = {m["name"] for m in json["members"]}
            label = next(label for label, words in groups.items() if set(words) == seen)
            data = {
                "name": "animal" if reuse else label,
                "parent": "entity",
                "residual_ids": [ids["outlier"]] if "outlier" in seen else [],
            }
        else:
            assert url.endswith("/name-cluster")
            assert {m["name"] for m in json["members"]} == set(groups)
            data = {"label": "animal", "confidence": 0.9}
        return httpx.Response(200, json=data, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    emergence, rollup = handlers(hcg, sync, rollup_sim_threshold=0.7)
    emergence(root)
    # The excluded member remains in the ordinary pool on the next pass.
    assert [m.uuid for m in load_type_members(hcg, sync, root)] == [ids["outlier"]]
    rollup()
    catalog = {n["name"]: n["uuid"] for n in hcg.get_all_type_definitions()}
    wanted = {"animal"} if reuse else set(names)
    assert Counter(encoded) == Counter(wanted)
    assert set(catalog) == wanted | {"entity"}
    for label in wanted:
        assert list(
            sync.get_embedding("Entity", catalog[label])["embedding"]
        ) == pytest.approx(names[label])

    expected = {catalog["animal"]: root, ids["outlier"]: root}
    for label, members in groups.items():
        parent = catalog["animal" if reuse else label]
        if not reuse:
            expected[parent] = catalog["animal"]
        expected.update({ids[m]: parent for m in members if m != "outlier"})
    edges = hcg.get_unique_is_a_edges(list(expected))
    assert {child: pair[0] for child, pair in edges.items()} == expected
    for _ in range(3):
        for key in catalog.values():
            emergence(key)
        rollup()
        assert hcg.get_unique_is_a_edges(list(expected)) == edges
        assert Counter(encoded) == Counter(wanted)
        assert len(hcg.get_all_type_definitions()) == len(catalog)


def test_explicit_competing_directions_preserve_one_acyclic_link(graph):
    hcg, sync, root = graph
    a, b, x, y = [
        hcg.add_node(name=name, node_type="entity") for name in ("a", "b", "x", "y")
    ]
    for child, parent in ((a, root), (b, root), (x, a), (y, b)):
        hcg.add_edge(child, parent, "IS_A")
    hcg.add_edge(x, y, "HAS_PART")
    hcg.add_edge(y, x, "HAS_PART")
    _, rollup = handlers(hcg, sync)
    rollup()
    assert hcg.get_unique_is_a_parents([a, b]) in ({a: b, b: root}, {a: root, b: a})
    assert hcg.get_unique_is_a_parents([x, y]) == {x: a, y: b}
    (ambiguous,) = hcg.list_all_edges(relation_type="AMBIGUOUS_SUBSUMPTION")
    assert {ambiguous["source"], ambiguous["target"]} == {a, b}
