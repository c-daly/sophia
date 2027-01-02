"""Exercise type identity through normal proposal ingestion, Neo4j and Milvus."""

from collections import Counter
import os
from unittest.mock import Mock
from uuid import uuid4

import httpx
import pytest

from sophia.ingestion.proposal_processor import ProposalProcessor
from sophia.maintenance.config import MaintenanceConfig
from sophia.maintenance.emergence_handler import (
    build_emergence_handler,
    load_type_members,
)
from sophia.maintenance.emergence_types import EmergentCluster, Member, NameResult
from sophia.maintenance.type_minting import mint_type

pytestmark = pytest.mark.integration
DIM = int(os.getenv("LOGOS_EMBEDDING_DIM", "384"))
MODEL = "synthetic-test"


def vector(index):
    row = [0.0] * DIM
    row[index] = 1.0
    return row


@pytest.fixture
def created(embedding_stores):
    hcg, _ = embedding_stores
    keys = []
    yield keys
    for key in reversed(keys):
        hcg.delete_node(key)


def test_learned_type_is_searchable_and_missing_name_is_repaired(
    embedding_stores, created, monkeypatch
):
    hcg, sync = embedding_stores
    parent = hcg.add_node(name="group", node_type="concept")
    created.append(parent)
    members = []
    for i, name in enumerate(["calculus", "algebra"]):
        key = hcg.add_node(name=name, node_type="concept")
        created.append(key)
        sync.upsert_embedding("Entity", key, vector(i), MODEL)
        members.append(
            Member(key, name, vector(i), Counter(), "concept", None, model=MODEL)
        )

    embed = Mock(return_value=(vector(2), MODEL))
    key = mint_type(
        EmergentCluster(members),
        NameResult("mathematics", "", 0.8),
        hcg=hcg,
        milvus=sync,
        embed=embed,
        parent_type_uuid=parent,
        source_cluster_id=str(uuid4()),
        realm="concept",
    )
    created.append(key)
    embed.assert_called_once_with("mathematics")
    for member in members:
        hcg.add_edge(member.uuid, key, "IS_A")
    expected = {m.uuid: key for m in members} | {key: parent}
    edges = hcg.get_unique_is_a_edges(list(expected))
    assert {u: e[0] for u, e in edges.items()} == expected

    row = sync.get_embedding("Entity", key)
    assert row["embedding_model"] == MODEL
    assert list(row["embedding"]) == vector(2)
    assert [n["uuid"] for n in hcg.get_members_of_type(parent)] == [key]
    assert load_type_members(hcg, sync, parent) == []
    assert {m.uuid for m in load_type_members(hcg, sync, key)} == {
        m.uuid for m in members
    }

    sync.delete_embedding("Entity", key)
    assert sync.get_embedding("Entity", key) is None
    post = Mock(
        return_value=httpx.Response(
            200,
            json={"embedding": vector(2), "model": MODEL, "dimension": DIM},
            request=httpx.Request("POST", "http://hermes/embed_text"),
        )
    )
    monkeypatch.setattr(httpx, "post", post)
    scan = build_emergence_handler(
        config=MaintenanceConfig(min_cluster_size=3),
        hcg=hcg,
        milvus=sync,
        event_bus=None,
        hermes_url="http://hermes",
        token="",
    )
    for _ in range(3):
        scan(key)
    post.assert_called_once()
    assert post.call_args.kwargs["json"] == {"text": "mathematics"}
    assert list(sync.get_embedding("Entity", key)["embedding"]) == vector(2)

    def mention(name):
        result = ProposalProcessor(hcg, sync).process(
            {
                "proposal_id": str(uuid4()),
                "proposed_nodes": [
                    {
                        "name": name,
                        "type": "entity",
                        "embedding": vector(2),
                        "model": MODEL,
                    }
                ],
            }
        )
        created.extend(result["stored_node_ids"])
        return result

    # Changing the realm hint cannot move the repaired type.
    result = mention("mathematics")
    assert not result["stored_node_ids"]
    assert [item["node_uuid"] for item in result["relevant_context"]] == [key]
    assert hcg.get_unique_is_a_edges(list(expected)) == edges

    # Identical embedding, different name. Keep both identities and recover
    # each one independently on subsequent mentions.
    (alias,) = mention("maths")["stored_node_ids"]
    assert alias != key
    assert hcg.get_node(alias)["name"] == "maths"
    assert list(sync.get_embedding("Entity", alias)["embedding"]) == vector(2)
    for name, identity in (("maths", alias), ("mathematics", key)):
        again = mention(name)
        assert not again["stored_node_ids"]
        assert [item["node_uuid"] for item in again["relevant_context"]] == [identity]
    assert hcg.get_unique_is_a_edges(list(expected)) == edges

    # An older graph can already contain a separate content node with
    # the very same label. Searching the shared index must not pick one
    # arbitrarily and attach a relationship to it.
    other = hcg.add_node(name="mathematics", node_type="entity")
    created.append(other)
    sync.upsert_embedding("Entity", other, vector(2), MODEL)
    tied = ProposalProcessor(hcg, sync).process(
        {
            "proposal_id": str(uuid4()),
            "document_embedding": {"embedding": vector(2), "model": MODEL},
            "proposed_nodes": [
                {"name": "mathematics", "embedding": vector(2), "model": MODEL},
                {"name": "calculus", "embedding": vector(0), "model": MODEL},
            ],
            "proposed_edges": [
                {
                    "source_name": "mathematics",
                    "relation": "INCLUDES",
                    "target_name": "calculus",
                }
            ],
        }
    )
    created.extend(tied["stored_node_ids"])
    assert not tied["stored_node_ids"] and not tied["stored_edge_ids"]
    assert {key, other} <= {n["node_uuid"] for n in tied["relevant_context"]}
    assert hcg.get_unique_is_a_edges(list(expected)) == edges


@pytest.mark.parametrize(
    "hint, realm, coordinate",
    [("location", "entity", 3), ("goal", "concept", 4), ("action", "process", 5)],
)
def test_ingestion_keeps_realm_triage_with_one_shared_index(
    embedding_stores, created, hint, realm, coordinate
):
    hcg, sync = embedding_stores
    uid = str(uuid4())
    result = ProposalProcessor(hcg, sync).process(
        {
            "proposal_id": uid,
            "proposed_nodes": [
                {
                    "name": f"sample {hint}",
                    "type": hint,
                    "embedding": vector(coordinate),
                    "model": MODEL,
                }
            ],
        }
    )
    created.extend(result["stored_node_ids"])
    (key,) = result["stored_node_ids"]
    assert hcg.get_node(key)["type"] == realm
    assert list(sync.get_embedding("Entity", key)["embedding"]) == vector(coordinate)
