"""Ordinary label embeddings, including recovery of an existing type."""

from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from logos_hcg.sync import MilvusSyncError

from sophia.maintenance.config import MaintenanceConfig
from sophia.maintenance.emergence_handler import build_emergence_handler
from sophia.maintenance.hermes_naming import embed_name
from sophia.maintenance.type_minting import ensure_type_embedding


def response(**fields):
    data = {"embedding": [0.0, 1.0], "dimension": 2, "model": "encoder"}
    return httpx.Response(
        200, json={**data, **fields}, request=httpx.Request("POST", "http://hermes")
    )


@pytest.fixture
def index(monkeypatch):
    collection = Mock()
    collection.schema.fields = [SimpleNamespace(name="embedding", params={"dim": 2})]
    collection.query.return_value = [{"embedding_model": "encoder"}]
    monkeypatch.setattr("pymilvus.Collection", Mock(return_value=collection))
    milvus = Mock(alias="graph")
    milvus.get_embedding.return_value = None
    return milvus


def test_periodic_scan_recovers_an_old_type_even_without_enough_members(
    index, monkeypatch
):
    hcg = Mock()
    hcg.get_node.return_value = {"uuid": "graph-key", "name": "sea bird"}
    hcg.get_members_of_type.return_value = []
    post = Mock(side_effect=[httpx.ConnectError("offline"), response()])
    monkeypatch.setattr(httpx, "post", post)
    scan = build_emergence_handler(
        config=MaintenanceConfig(),
        hcg=hcg,
        milvus=index,
        event_bus=None,
        hermes_url="http://hermes/",
        token="test-token",
    )
    scan("graph-key")
    index.upsert_embedding.assert_not_called()
    hcg.get_members_of_type.assert_called_once_with("graph-key", instances_only=True)

    scan("graph-key")
    assert post.call_args.args == ("http://hermes/embed_text",)
    assert post.call_args.kwargs["json"] == {"text": "sea bird"}
    assert post.call_args.kwargs["headers"]["Authorization"] == "Bearer test-token"
    index.upsert_embedding.assert_called_once_with(
        node_type="Entity", uuid="graph-key", embedding=[0.0, 1.0], model="encoder"
    )
    index.get_embedding.return_value = {"embedding": [0.0, 1.0]}
    scan("graph-key")
    assert post.call_count == 2
    index.upsert_embedding.assert_called_once()
    hcg.add_node.assert_not_called()
    hcg.add_edge.assert_not_called()


@pytest.mark.parametrize(
    "name",
    [
        "root",
        "Node",
        "concept",
        "process",
        "ENTITY",
        "cognition",
        "reserved_goal",
        "_system",
        "",
        None,
    ],
)
def test_structural_nodes_do_not_create_content_rows(index, name):
    embed = Mock()
    ensure_type_embedding("key", name, milvus=index, embed=embed)
    index.get_embedding.assert_not_called()
    embed.assert_not_called()
    index.upsert_embedding.assert_not_called()


def test_promoting_an_existing_node_preserves_its_original_embedding(index):
    index.get_embedding.return_value = {
        "embedding": [0.8, 0.6],
        "embedding_model": "encoder",
    }
    embed = Mock()
    ensure_type_embedding("key", "pilot", milvus=index, embed=embed)
    index.get_embedding.assert_called_once_with(node_type="Entity", uuid="key")
    embed.assert_not_called()
    index.upsert_embedding.assert_not_called()


@pytest.mark.parametrize(
    "fields",
    [
        {"embedding": [1.0], "dimension": 1},
        {"model": "other-encoder"},
        {"model": ""},
        {"model": "unknown"},
        {"dimension": 3},
        {"embedding": [False, 1.0]},
        {"embedding": [0.0, 0.0]},
        {"embedding": []},
        {"embedding": "12"},
    ],
)
def test_bad_or_incompatible_response_cannot_resize_or_pollute_content(
    index, monkeypatch, fields
):
    post = Mock(return_value=response(**fields))
    monkeypatch.setattr(httpx, "post", post)
    ensure_type_embedding(
        "key",
        "bird",
        milvus=index,
        embed=lambda name: embed_name(name, hermes_url="http://hermes", token=""),
    )
    post.assert_called_once()
    index.upsert_embedding.assert_not_called()
    index.ensure_collection.assert_not_called()


@pytest.mark.parametrize("exists", [True, False])
def test_only_a_missing_collection_can_bootstrap_after_read_error(
    index, monkeypatch, exists
):
    index.get_embedding.side_effect = MilvusSyncError("missing or unavailable")
    has = Mock(return_value=exists)
    monkeypatch.setattr("pymilvus.utility.has_collection", has)
    embed = Mock(return_value=([1.0, 0.0], "encoder"))
    ensure_type_embedding("key", "bird", milvus=index, embed=embed)
    has.assert_called_once_with("hcg_entity_embeddings", using="graph")
    if exists:
        embed.assert_not_called()
        index.upsert_embedding.assert_not_called()
    else:
        index.upsert_embedding.assert_called_once_with(
            node_type="Entity", uuid="key", embedding=[1.0, 0.0], model="encoder"
        )
