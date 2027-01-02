"""Apply evidence to ordinary HCG nodes using existing Neo4j transactions."""

from __future__ import annotations

from collections.abc import Mapping
from itertools import batched
from typing import Any

from neo4j import Driver, ManagedTransaction

from sophia.hcg_client.confidence import REPORTS, SOURCE_TAG, Confidence, probability


# Read only evidence fields. Large payloads and embeddings stay in the graph.
_PROJECTION = """
    n{.confidence, .confidence_prior, .confidence_alpha, .confidence_beta,
      .confidence_unattributed_for, .confidence_unattributed_against,
      .__sophia_confidence_reports, .source, .source_service, .derivation,
      .placed_by, .proposal_processing_id, .extraction_confidence}
"""


def _legacy_estimate(props: dict[str, Any]) -> bool:
    return (
        "proposal_processing_id" in props
        and "extraction_confidence" not in props
        and "confidence_prior" not in props
        and "hermes" in (props.get("source"), props.get("source_service"))
    )


def _read(props: dict[str, Any]) -> tuple[Confidence, dict[str, Any]]:
    """Preserve legacy extraction estimates without inventing a report."""
    if not _legacy_estimate(props):
        return Confidence.read(props), {}
    estimate = probability(props.get("confidence"))
    confidence = Confidence.read({**props, "confidence": None})
    if estimate is not None:
        return confidence, {"extraction_confidence": estimate}
    # Mark the repair so a later scan cannot invent an extractor estimate.
    return confidence, {"confidence_prior": confidence.initial}


def _source(tx: ManagedTransaction, conversation: str | None) -> tuple[str, float]:
    """Attribution requires one explicit, locally established reliability claim."""
    if conversation is not None:
        matches = list(
            tx.run(
                """
            MATCH (s:Node {confidence_source_for: $conversation})
            WHERE $tag IN s.tags AND s.proposal_processing_id IS NULL
              AND NOT s:WithdrawnRelationship
            RETURN s.uuid AS uuid, s.confidence AS rating LIMIT 2
            """,
                tag=SOURCE_TAG,
                conversation=conversation,
            )
        )
        if len(matches) == 1:
            rating = probability(matches[0]["rating"])
            source = matches[0]["uuid"]
            if rating is not None and isinstance(source, str) and source:
                return source, rating
    return "", 0.5


def _ratings(tx: ManagedTransaction, sources: set[str]) -> dict[str, float]:
    """Read only the direct dependencies of the affected claims."""
    if not sources:
        return {}
    rows = tx.run(
        """
        UNWIND $sources AS uuid
        MATCH (s:Node {uuid: uuid})
        WHERE $tag IN s.tags AND s.proposal_processing_id IS NULL
          AND NOT s:WithdrawnRelationship
        RETURN s.uuid AS uuid, s.confidence AS rating
        """,
        sources=sorted(sources),
        tag=SOURCE_TAG,
    )
    return {
        row["uuid"]: value
        for row in rows
        if (value := probability(row["rating"])) is not None
    }


def _apply(
    tx: ManagedTransaction,
    ids: list[str],
    *,
    claims: Mapping[str, bool] | None = None,
    conversation_id: str | None = None,
) -> dict[str, float]:
    """Lock claims in stable order. The caller owns deduplication and commit."""
    source, rating = _source(tx, conversation_id)
    # Repair also reaches old records without a UUID, via a short-lived
    # element ID. Live reports must resolve by their durable HCG identity.
    match = (
        "MATCH (n:Node) WHERE elementId(n) = id"
        if claims is None
        else "MATCH (n:Node {uuid: id})"
    )
    rows = tx.run(
        f"""
        UNWIND $ids AS id
        {match}
        WITH n ORDER BY n.uuid
        SET n.__sophia_confidence_lock = true
        REMOVE n.__sophia_confidence_lock
        RETURN elementId(n) AS id, n.uuid AS uuid, {_PROJECTION} AS props
        """,
        ids=ids,
    )
    records = []
    dependencies: set[str] = set()
    for row in rows:
        uuid = row["uuid"]
        if claims is not None and uuid == source:
            continue
        props = {k: v for k, v in row["props"].items() if v is not None}
        confidence, changes = _read(props)
        if claims is not None:
            confidence = confidence.report(claims[uuid], source=source, rating=rating)
        records.append((row["id"], props, confidence, changes))
        dependencies.update(key for key in confidence.reports if key)

    ratings = _ratings(tx, dependencies)
    updates = []
    for key, props, confidence, changes in records:
        if confidence.reports:
            changes.update(confidence.reweight(ratings).properties())
        else:
            changes["confidence"] = confidence.initial
        if any(props.get(k) != v for k, v in changes.items()):
            updates.append({"id": key, "props": changes})
    if not updates:
        return {}
    return {
        row["id"]: row["score"]
        for row in tx.run(
            """
            UNWIND $updates AS item
            MATCH (n:Node) WHERE elementId(n) = item.id
            SET n += item.props
            RETURN coalesce(n.uuid, elementId(n)) AS id, n.confidence AS score
            """,
            updates=updates,
        )
    }


def apply_reports(
    tx: ManagedTransaction, claims: Mapping[str, bool], conversation_id: str
) -> dict[str, float]:
    """Apply one resolved user occurrence within its durable receipt."""
    return _apply(tx, list(claims), claims=claims, conversation_id=conversation_id)


def reconcile(driver: Driver, database: str) -> int:
    """Repair missing scores and revisit directly attributed claims in batches."""
    total = 0
    with (
        driver.session(database=database, fetch_size=256) as scan,
        driver.session(database=database) as writer,
    ):
        rows = scan.run(
            f"""
            MATCH (n:Node)
            WHERE n.confidence IS NULL OR NOT coalesce(
                toFloatOrNull(n.confidence) = n.confidence
                AND n.confidence >= 0 AND n.confidence <= 1, false)
            OR n.{REPORTS} IS NOT NULL
            OR (n.proposal_processing_id IS NOT NULL AND n.extraction_confidence IS NULL
                AND n.confidence_prior IS NULL
                AND (n.source = 'hermes' OR n.source_service = 'hermes'))
            RETURN elementId(n) AS id
            """
        )
        for page in batched(rows, 256):
            total += len(writer.execute_write(_apply, [row["id"] for row in page]))
    return total
