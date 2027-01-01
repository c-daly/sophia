"""Shared Milvus routing for graph content, including learned types."""

from __future__ import annotations

from typing import Any, Final

CONTENT_COLLECTION: Final = "Entity"


def missing_content_space(
    milvus: Any, uuid: str
) -> tuple[int | None, str | None] | None:
    """Return the index constraints for a missing row, or None if already indexed.

    Foundry 0.7.7 can recreate a collection on a dimension mismatch. A background
    repair must never select a new dimension for the ordinary content index.
    """
    from logos_hcg.sync import COLLECTION_NAMES, MilvusSyncError
    from pymilvus import Collection, utility

    name = COLLECTION_NAMES[CONTENT_COLLECTION]
    try:
        if milvus.get_embedding(node_type=CONTENT_COLLECTION, uuid=uuid) is not None:
            return None
    except MilvusSyncError:
        # Without a dimension override, the first normal write creates the
        # index at the measured width. Never treat a failed read as a miss.
        if not utility.has_collection(name, using=milvus.alias):
            return None, None
        raise
    collection = Collection(name, using=milvus.alias)
    field = next(f for f in collection.schema.fields if f.name == "embedding")
    rows = collection.query(
        expr='embedding_model not in ["", "unknown"]',
        output_fields=["embedding_model"],
        limit=1,
    )
    return int(field.params["dim"]), rows[0]["embedding_model"] if rows else None
