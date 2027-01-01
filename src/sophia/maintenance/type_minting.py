"""Mint a named cluster and its first parent atomically, then index the name."""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from sophia.hcg_client.embeddings import CONTENT_COLLECTION, missing_content_space
from sophia.hcg_client.relationships import Evidence, Relationship
from sophia.maintenance import changes
from sophia.maintenance.emergence_types import EmergentCluster, NameResult
from sophia.maintenance.realms import is_domain_name

logger = logging.getLogger(__name__)

EmbedName = Callable[[str], tuple[list[float], str]]


def ensure_type_embedding(
    uuid: str, name: str, *, milvus: Any, embed: EmbedName
) -> None:
    """Fill a missing name embedding without replacing an existing content row.

    The graph remains authoritative if Hermes or Milvus is unavailable. The
    next periodic emergence job revisits the same node, including older types.
    """
    if not uuid or not is_domain_name(name):
        return
    try:
        space = missing_content_space(milvus, uuid)
        if space is None:
            return
        width, existing_model = space
        vector, model = embed(name)
        if width not in (None, len(vector)) or existing_model not in (None, model):
            raise ValueError(
                "Hermes and the content index use different embedding spaces"
            )
        milvus.upsert_embedding(
            node_type=CONTENT_COLLECTION, uuid=uuid, embedding=vector, model=model
        )
    except Exception as exc:
        logger.warning(
            "Type name embedding deferred for %s (%s)", uuid, type(exc).__name__
        )


def mint_type(
    cluster: EmergentCluster,
    name: NameResult,
    *,
    hcg: Any,
    milvus: Any,
    embed: EmbedName,
    source_cluster_id: str,
    # Required: drainage callers always resolve and pass a real parent uuid
    # (a resolved parent or the source realm root). No `type_<name>` slug
    # default -- type identity is an opaque uuid, never name-encoded.
    parent_type_uuid: str,
    # The realm this type roots into (entity/concept/process), stamped as the
    # node `.type`. Type-ness itself is NOT stamped -- it is positional (the
    # incoming IS_A edge); `.type` carries the realm, uniform with content nodes.
    realm: str,
    placed_by: str | None = None,
) -> str:
    """Create the type node, wire its IS_A edge and index its own name.

    The type uuid is an opaque ``uuid4`` -- type identity is positional (the
    incoming IS_A edges), NOT encoded in the uuid. The node ``.type`` holds the
    REALM (entity/concept/process), the same field content nodes use; "is this a
    type?" is answered positionally (does anything IS_A it?), never by a stored
    ``type_definition`` label. Two clusters Hermes happens to name identically
    still mint distinct type nodes keyed by their own UUIDs.
    Members are NOT touched here -- membership is the instance->type IS_A edge,
    re-pointed onto this type by the draining caller through
    ``placement.reparent`` (B2/B3, DESIGN §3).
    """
    type_uuid = str(uuid4())
    now = datetime.now(timezone.utc).isoformat()
    name_history = [
        {
            "name": name.label,
            "named_at": now,
            "reason": "emergence",
            "source_cluster_id": source_cluster_id,
            "hermes_confidence": name.confidence,
        }
    ]

    def create() -> None:
        hcg.add_node(
            name=name.label,
            node_type=realm,
            uuid=type_uuid,
            properties={"name_history": name_history},
            source="emergence",
        )
        # The subject is new. No previous occurrence can be grounded to its
        # identity. Keep the naming decision in provenance for later review.
        hcg.relationships.apply(
            Relationship(type_uuid, "IS_A", parent_type_uuid),
            "assert",
            Evidence(placed_by or "type_minting", origin=source_cluster_id),
            properties={"placed_by": placed_by} if placed_by else None,
            life_id=changes.life_id(),
        )

    hcg.write_transaction(create)
    ensure_type_embedding(type_uuid, name.label, milvus=milvus, embed=embed)

    logger.info(
        "Minted type %s (%s) from %d members", name.label, type_uuid, cluster.size
    )
    return type_uuid
