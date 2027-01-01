"""Mint a graph node for a named cluster and index the name as ordinary content.

`mint_type` creates one NEW type-definition from a cluster:
- create a `:Node` type-definition under its parent with name_history lineage,
- index its name under its own UUID,
- wire its own single upward IS_A edge to the parent type-definition.

Membership is the instance->type IS_A edge now, NOT a `type_uuid` property
(B2/B3, DESIGN §3): minting does NOT touch the members. The draining caller
(`EmergenceHandler._place_cluster`) owns member placement -- it re-points each
fitting member's single upward IS_A edge onto this type through
`placement.reparent`.

HCGClient encodes nested properties (name_history) transparently. No `ancestors`
property is stored: structure (the IS_A edges) is the membership/typing fact,
walked on demand (DESIGN §3). Deciding whether to mint here vs. reuse an
existing same-name type is the caller's job -- see
`EmergenceHandler._place_cluster` (the flat parent-driven cascade).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from sophia.hcg_client.embeddings import CONTENT_COLLECTION, missing_content_space
from sophia.maintenance.changes import record_membership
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
    hcg.add_node(
        name=name.label,
        node_type=realm,
        uuid=type_uuid,
        properties={
            # No `is_type_definition` flag and no `type_`-encoded uuid: the type
            # layer is detected POSITIONALLY (a node is a type iff it has an
            # incoming IS_A edge), not from the uuid or a stored flag. No
            # `ancestors` snapshot either: the IS_A edge below IS the
            # membership/typing structure, walked on demand (DESIGN §3).
            "name_history": name_history,
        },
        source="emergence",
    )
    # Wire the minted type into the IS_A hierarchy under its parent. This edge
    # IS the membership/typing structure (walked on demand), so there is no
    # redundant `ancestors` property to keep in sync (new_type IS_A parent).
    edge = hcg.add_edge(
        type_uuid,
        parent_type_uuid,
        "IS_A",
        properties={"placed_by": placed_by} if placed_by else None,
    )
    record_membership(type_uuid, None, parent_type_uuid, edge)

    ensure_type_embedding(type_uuid, name.label, milvus=milvus, embed=embed)

    # Members are NOT retyped here. Membership is the instance->type IS_A edge
    # (B2/B3, DESIGN §3): the draining caller re-points each fitting member's
    # single upward IS_A edge onto this type via placement.reparent. mint_type
    # only owns the type-definition node, its name embedding, and its IS_A edge to
    # the parent (created above). No `type_uuid`/`type` property is stamped.
    logger.info(
        "Minted type %s (%s) from %d members", name.label, type_uuid, cluster.size
    )
    return type_uuid
