"""Exercise current HCG correspondences and historical exact cues in real Neo4j."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
import os
from uuid import uuid4

from neo4j import GraphDatabase
import pytest
import torch

from sophia.cognition import graph_bindings
from sophia.cognition.experience_store import Neo4jExperienceStore, OwnershipError
from sophia.cognition.graph_bindings import (
    GRAPH_BINDING_PROPERTY,
    GraphBindingIntegrityError,
    Neo4jGraphBindingRegistry,
)
from sophia.cognition.tensors import byte_equal, content_digest
from sophia.hcg_client import HCGClient

pytestmark = pytest.mark.integration


@pytest.fixture
def binding_graph():
    variables = (
        "SOPHIA_DELIVERY_TEST_NEO4J_URI",
        "SOPHIA_DELIVERY_TEST_NEO4J_USER",
        "SOPHIA_DELIVERY_TEST_NEO4J_PASSWORD",
        "SOPHIA_DELIVERY_TEST_MARKER",
    )
    if not all(os.getenv(name) for name in variables):
        pytest.skip(
            "explicitly marked disposable Neo4j required for graph-binding tests"
        )
    uri, user, password, marker = (os.environ[name] for name in variables)
    with GraphDatabase.driver(uri, auth=(user, password)) as driver:
        with driver.session(database="neo4j") as session:
            assert (
                session.run(
                    "MATCH (n:SophiaDeliveryTestMarker {id:$marker}) RETURN count(n) AS count",
                    marker=marker,
                ).single(strict=True)["count"]
                == 1
            ), "disposable graph-binding database marker absent"
    hcg = HCGClient(neo4j_uri=uri, neo4j_username=user, neo4j_password=password)
    nodes, lives = [], []

    def create(name: str, node_type: str = "entity"):
        uuid = hcg.add_node(name=name, node_type=node_type, source="binding-test")
        nodes.append(uuid)
        return uuid

    def life():
        life_id = "binding-test-" + str(uuid4())
        lives.append(life_id)
        return life_id

    try:
        yield hcg, create, life
    finally:
        for uuid in nodes:
            hcg.delete_node(uuid)
        with hcg.driver.session(database="neo4j") as session:
            session.run(
                "MATCH (n) WHERE n.life_id IN $lives AND (n:SophiaGraphBinding OR n:SophiaMemoryLife) DETACH DELETE n",
                lives=lives,
            ).consume()
        hcg.close()


def test_establishment_persists_exact_bytes_and_actual_hcg_reference(binding_graph):
    hcg, create, life = binding_graph
    node = create("Paris")
    life_id = life()
    owner = Neo4jExperienceStore(hcg.driver)
    owner.claim(life_id, "owner")

    def runner(operation):
        return owner.run_owned(life_id, "owner", operation)

    try:
        registry = Neo4jGraphBindingRegistry(hcg, life_id, owned_transaction=runner)
        assert registry.establish(node, "Lyon", "alias") is None
        assert registry.establish(node, "PARIS", "alias") is None
        assert GRAPH_BINDING_PROPERTY not in hcg.get_node(node)["properties"]
        binding = registry.establish(node, " Paris ", "first")
        assert binding is not None
        ref = binding.reference
        assert (
            ref.node_uuid == node and ref.name == "Paris" and ref.node_type == "entity"
        )
        assert ref.established_event_id == "first"
        assert ref.vector_digest == content_digest(binding.cue)
        props = hcg.get_node(node)["properties"]
        assert props[GRAPH_BINDING_PROPERTY] == {life_id: ref.model_dump(mode="json")}
        assert "__sophia_binding_lock" not in props
        successor = Neo4jGraphBindingRegistry(hcg, life_id, owned_transaction=runner)
        recalled = successor.read(ref)
        assert byte_equal(recalled.cue, binding.cue)
        assert successor.resolve(ref).reference == ref
        binding.cue.zero_()  # Returned tensors never mutate retained bytes.
        assert byte_equal(successor.read(ref).cue, recalled.cue)
        established_again = successor.establish(node, "Paris", "later")
        assert established_again.reference == ref
        assert byte_equal(established_again.cue, recalled.cue)
        with hcg.driver.session(database="neo4j") as session:
            row = session.run(
                "MATCH (b:SophiaGraphBinding {life_id:$life}) "
                "RETURN count(b) AS count, count(CASE WHEN b:Node THEN 1 END) AS semantic",
                life=life_id,
            ).single(strict=True)
        assert row["count"] == 1 and row["semantic"] == 0
    finally:
        owner.release(life_id, "owner")


def test_changed_meaning_invalidates_current_reference_but_retains_history(
    binding_graph,
):
    hcg, create, life = binding_graph
    node = create("Paris")
    life_id = life()
    registry = Neo4jGraphBindingRegistry(hcg, life_id)
    first = registry.establish(node, "Paris", "first")
    hcg.update_node(node, {"name": "Lyon"})
    assert registry.resolve(first.reference) is None
    assert life_id not in hcg.get_node(node)["properties"][GRAPH_BINDING_PROPERTY]
    assert byte_equal(registry.read(first.reference).cue, first.cue)
    assert registry.establish(node, "Paris", "alias") is None
    second = registry.establish(node, "Lyon", "second")
    assert second.reference.binding_id != first.reference.binding_id
    assert not byte_equal(second.cue, first.cue)
    assert registry.resolve(second.reference) is not None
    hcg.update_node(node, {"type": "concept"})
    assert registry.resolve(second.reference) is None
    third = registry.establish(node, "Lyon", "third")
    assert third.reference.meaning_digest != second.reference.meaning_digest
    assert third.reference.node_type == "concept"

    # A previously observed stale reference must not revive merely because
    # the visible name/type becomes equal to the original fingerprint again.
    hcg.update_node(node, {"name": "Paris", "type": "entity"})
    assert registry.resolve(first.reference) is None
    reestablished = registry.establish(node, "Paris", "fourth")
    assert reestablished.reference == first.reference
    assert byte_equal(reestablished.cue, first.cue)
    hcg.delete_node(node)
    assert registry.resolve(first.reference) is None
    assert registry.establish(node, "Paris", "missing") is None
    assert byte_equal(registry.read(first.reference).cue, first.cue)
    assert byte_equal(registry.read(third.reference).cue, third.cue)


def test_distinct_lives_retain_their_own_reference_on_shared_hcg_node(binding_graph):
    hcg, create, life = binding_graph
    node = create("Shared")
    first_life, second_life = life(), life()
    first = Neo4jGraphBindingRegistry(hcg, first_life)
    second = Neo4jGraphBindingRegistry(hcg, second_life)
    # Create the constraints before starting the independent life transactions.
    assert first.establish(node, "alias", "invalid") is None
    assert second.establish(node, "alias", "invalid") is None
    barrier = Barrier(2)

    def contribute(registry, event_id):
        barrier.wait(timeout=5)
        return registry.establish(node, "Shared", event_id)

    with ThreadPoolExecutor(max_workers=2) as executor:
        a = executor.submit(contribute, first, "same-event")
        b = executor.submit(contribute, second, "same-event")
        binding_a, binding_b = a.result(timeout=10), b.result(timeout=10)
    assert binding_a.reference.binding_id != binding_b.reference.binding_id
    assert byte_equal(binding_a.cue, binding_b.cue)
    refs = hcg.get_node(node)["properties"][GRAPH_BINDING_PROPERTY]
    assert refs == {
        first_life: binding_a.reference.model_dump(mode="json"),
        second_life: binding_b.reference.model_dump(mode="json"),
    }
    assert first.resolve(binding_b.reference) is None
    assert second.resolve(binding_a.reference) is None
    assert first.resolve(binding_a.reference) is not None
    assert second.resolve(binding_b.reference) is not None
    hcg.update_node(node, {"name": "Changed"})
    assert first.resolve(binding_a.reference) is None
    assert second_life in hcg.get_node(node)["properties"][GRAPH_BINDING_PROPERTY]


def test_shared_cue_preserves_both_node_identities_after_schema_upgrade(binding_graph):
    hcg, create, life = binding_graph
    first, second, life_id = create("Paris"), create("Paris"), life()
    assert first != second
    with hcg.driver.session(database=hcg.database) as session:
        # Other tests may already have installed the replacement index.
        session.run("DROP INDEX sophia_graph_binding_cue IF EXISTS").consume()
        session.run(
            "CREATE CONSTRAINT sophia_graph_binding_vector IF NOT EXISTS "
            "FOR (b:SophiaGraphBinding) REQUIRE (b.life_id,b.vector_digest) IS UNIQUE"
        ).consume()
    registry = Neo4jGraphBindingRegistry(hcg, life_id)
    left = registry.establish(first, "Paris", "earlier")
    right = registry.establish(second, "Paris", "later")
    assert left is not None and right is not None
    assert byte_equal(left.cue, right.cue)
    assert left.reference.binding_id != right.reference.binding_id
    reopened = Neo4jGraphBindingRegistry(hcg, life_id)
    for node, binding in ((first, left), (second, right)):
        assert reopened.read(binding.reference).reference.node_uuid == node
        current = reopened.resolve(binding.reference)
        assert current is not None and current.reference == binding.reference
    hcg.update_node(first, {"name": "Lyon"})
    assert reopened.resolve(left.reference) is None
    assert reopened.resolve(right.reference) is not None


def test_vector_collision_and_corrupt_payload_fail_closed(binding_graph, monkeypatch):
    hcg, create, life = binding_graph
    left, right, life_id = create("Left"), create("Right"), life()
    registry = Neo4jGraphBindingRegistry(hcg, life_id)
    forced = torch.ones(2048, dtype=torch.complex64)
    monkeypatch.setattr(graph_bindings, "_meaning_cue", lambda *_: forced.clone())
    first = registry.establish(left, "Left", "first")
    assert first is not None
    assert registry.establish(right, "Right", "collision") is None
    assert GRAPH_BINDING_PROPERTY not in hcg.get_node(right)["properties"]
    assert byte_equal(registry.read(first.reference).cue, forced)
    forged = first.reference.model_copy(update={"established_event_id": "forged"})
    assert registry.resolve(forged) is None
    with pytest.raises(GraphBindingIntegrityError, match="reference disagrees"):
        registry.read(forged)
    with hcg.driver.session(database="neo4j") as session:
        session.run(
            "MATCH (b:SophiaGraphBinding {life_id:$life,binding_id:$id}) SET b.cue=$corrupt",
            life=life_id,
            id=first.reference.binding_id,
            corrupt=bytearray(2048 * 8),
        ).consume()
    assert registry.resolve(first.reference) is None
    assert registry.establish(left, "Left", "retry-corrupt") is None
    with pytest.raises(GraphBindingIntegrityError, match="checksum"):
        registry.read(first.reference)


def test_stale_owner_cannot_establish_graph_reference_after_takeover(binding_graph):
    hcg, create, life = binding_graph
    node, life_id = create("Grounded"), life()
    old = Neo4jExperienceStore(hcg.driver)
    successor = Neo4jExperienceStore(hcg.driver)
    old.claim(life_id, "old")
    registry = Neo4jGraphBindingRegistry(
        hcg,
        life_id,
        owned_transaction=lambda op: old.run_owned(life_id, "old", op),
    )
    try:
        with hcg.driver.session(database="neo4j") as session:
            session.run(
                "MATCH (l:SophiaMemoryLife {life_id:$life}) SET l.lease_until=0",
                life=life_id,
            ).consume()
        successor.claim(life_id, "new")
        with pytest.raises(OwnershipError):
            registry.establish(node, "Grounded", "stale")
        assert GRAPH_BINDING_PROPERTY not in hcg.get_node(node)["properties"]
        new = Neo4jGraphBindingRegistry(
            hcg,
            life_id,
            owned_transaction=lambda op: successor.run_owned(life_id, "new", op),
        )
        binding = new.establish(node, "Grounded", "current")
        assert binding.reference.established_event_id == "current"
        assert new.resolve(binding.reference) is not None
    finally:
        old.release(life_id, "old")
        successor.release(life_id, "new")
