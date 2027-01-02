"""Lightweight wrapper around the shared LOGOS HCG client.

This module reuses the canonical `logos_hcg` package for connection management,
retry logic, and query helpers while layering on Sophia-specific SHACL
validation and helper methods that were previously duplicated in this repo.

Edges are stored as *reified* edge nodes connected to source/target via
structural :FROM/:TO native Neo4j relationships.  This mirrors the foundry's
``add_edge()`` contract established in Task 1 of the cognitive-loop plan.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, TypeVar, cast
from uuid import uuid4

from logos_config import get_env_value
from logos_hcg.client import HCGClient as LogosHCGClient
from neo4j import ManagedTransaction

from sophia.hcg_client import claim_evidence
from sophia.hcg_client.confidence import FIELDS, REPORTS, prior, probability
from sophia.hcg_client.relationships import Relationships
from sophia.hcg_client.shacl_validator import SHACLValidator

logger = logging.getLogger(__name__)
_T = TypeVar("_T")

# Bind only this client's operations in the current execution context. Other
# callers, including concurrent maintenance threads, retain their own sessions.
_BOUND_TRANSACTION: ContextVar[tuple[object, ManagedTransaction] | None] = ContextVar(
    "sophia_hcg_transaction", default=None
)

try:  # pragma: no cover - optional dependency checked at runtime
    from pymilvus import connections as milvus_connections
except ImportError:  # pragma: no cover - fallback when pymilvus missing
    milvus_connections = None  # type: ignore[assignment]


class HCGClient(LogosHCGClient):
    """Sophia-specific helper that extends the shared LOGOS HCG client."""

    _JSON_SENTINEL = "__LOGOS_JSON__:"

    def __init__(
        self,
        neo4j_uri: str = "bolt://localhost:7687",
        neo4j_username: str = "neo4j",
        neo4j_password: str = "logosdev",
        neo4j_database: str = "neo4j",
        milvus_host: Optional[str] = None,
        milvus_port: Optional[int] = None,
        validator: Optional[SHACLValidator] = None,
    ) -> None:
        """Initialize the client and SHACL validator.

        `milvus_host`/`milvus_port` are currently unused but we accept them to
        remain API-compatible with existing test fixtures and deployment
        scripts that still pass Milvus connection data alongside Neo4j creds.
        """
        self._validator = validator or SHACLValidator()
        self._milvus_host = milvus_host or get_env_value("MILVUS_HOST")
        port_value = milvus_port or get_env_value("MILVUS_PORT")
        try:
            self._milvus_port = int(port_value) if port_value else None
        except (TypeError, ValueError):
            logger.warning("Invalid MILVUS_PORT value: %s", port_value)
            self._milvus_port = None
        super().__init__(
            uri=neo4j_uri,
            user=neo4j_username,
            password=neo4j_password,
            database=neo4j_database,
        )

    # ------------------------------------------------------------------
    # Graph operations
    # ------------------------------------------------------------------

    @contextmanager
    def in_transaction(self, transaction: ManagedTransaction) -> Iterator[None]:
        """Run existing HCG operations inside the caller's managed transaction."""
        token = _BOUND_TRANSACTION.set((self, transaction))
        try:
            yield
        finally:
            _BOUND_TRANSACTION.reset(token)

    def _execute_query(
        self,
        query: str,
        parameters: dict[str, Any] | None = None,
        retry_count: int = 0,
    ) -> list[Any]:
        bound = _BOUND_TRANSACTION.get()
        if bound is not None and bound[0] is self:
            # The enclosing managed transaction owns retries and commit. Do
            # not open a separate auto-commit session for any read or write.
            return list(bound[1].run(query, parameters or {}))
        return super()._execute_query(query, parameters, retry_count)

    def write_transaction(self, operation: Callable[[], _T]) -> _T:
        """Join an ingestion transaction or run one retriable graph-only operation."""
        bound = _BOUND_TRANSACTION.get()
        if bound is not None and bound[0] is self:
            return operation()

        def run(tx: ManagedTransaction) -> _T:
            with self.in_transaction(tx):
                return operation()

        with self.driver.session(database=self.database) as session:
            return session.execute_write(run)

    @property
    def relationships(self) -> Relationships:
        return Relationships(self)

    def repair_confidence(self) -> int:
        """Reconcile old and explicitly attributed claims off the request path."""
        return claim_evidence.reconcile(self.driver, self.database)

    def apply_reports(
        self, claims: Mapping[str, bool], *, conversation_id: str
    ) -> dict[str, float]:
        """Apply reports atomically with their original delivery receipt."""
        bound = _BOUND_TRANSACTION.get()
        if bound is None or bound[0] is not self:
            raise RuntimeError("Confidence evidence requires a bound transaction")
        return claim_evidence.apply_reports(bound[1], claims, conversation_id)

    def add_node(
        self,
        name: str,
        node_type: str,
        uuid: Optional[str] = None,
        properties: Optional[Dict[str, Any]] = None,
        *,
        source: str = "unknown",
        derivation: str = "observed",
        confidence: Optional[float] = None,
        tags: Optional[List[str]] = None,
        links: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Create or update a node with logos-standard properties and provenance.

        Type hierarchy is expressed through IS_A edge nodes, not stored as
        node properties.  Use ``add_edge(relation="IS_A")`` for hierarchy.

        Args:
            name: Human-readable name (e.g., "red_block", "pick_action")
            node_type: Semantic type (e.g., "object", "action", "location")
            uuid: Unique identifier. If None, auto-generated. Provide to update existing.
            properties: Additional custom properties
            source: Module/job that created this node (e.g., "planner", "jepa_runner")
            derivation: How the node was derived: "observed", "imagined", "reflected"
            confidence: Finite initial estimate, preserved on subsequent merges
            tags: Free-form labels for classification
            links: Related entity IDs (e.g., {"process_ids": [...], "plan_id": "..."})

        Returns:
            The uuid of the created/updated node

        Raises:
            ValueError: If name or node_type is empty, or validation fails
        """
        if not name:
            raise ValueError("name cannot be empty")
        if not node_type:
            raise ValueError("node_type cannot be empty")

        # Generate UUID if not provided, reject empty string.
        # #148: identity is never name-based. Sophia is non-linguistic, so the
        # literal name string is not an identity key -- omitting the uuid always
        # mints a fresh uuid4. Entity deduplication is decided in embedding space
        # by the upstream resolver (proposal_processor), not by name+type
        # equality; folding two distinct entities together on a shared name would
        # be a lossy, text-based merge. Duplicates are recoverable; false merges
        # are not.
        if uuid is None:
            uuid = str(uuid4())
        elif uuid == "":
            raise ValueError("uuid cannot be empty")

        # Generate timestamps
        now = datetime.now(timezone.utc).isoformat()

        # Build provenance properties
        provenance: Dict[str, Any] = {
            "source": source,
            "derivation": derivation,
            "created": now,
            "updated": now,
            "tags": tags if tags is not None else (properties or {}).get("tags", []),
            "links": (
                links if links is not None else (properties or {}).get("links", {})
            ),
        }
        supplied = (
            (properties or {}).get("confidence") if confidence is None else confidence
        )
        provenance["confidence"] = prior(
            source=source, derivation=derivation, estimate=supplied
        )
        custom = {k: v for k, v in (properties or {}).items() if k not in FIELDS}
        merged_properties = {**custom, **provenance}

        node_data = {
            "uuid": uuid,
            "name": name,
            "type": node_type,
            "properties": merged_properties,
        }

        is_valid, errors = self._validator.validate_node(node_data)
        if not is_valid:
            raise ValueError(f"Node validation failed: {'; '.join(errors)}")

        query = """
        MERGE (n:Node {uuid: $uuid})
        ON CREATE SET n += $defaults
        SET n += $properties,
            n.confidence = coalesce(n.confidence, $defaults.confidence),
            n.name = $name,
            n.type = $type
        RETURN n.uuid as uuid
        """
        encoded_properties = self._encode_properties(
            cast(Mapping[str, Any], node_data["properties"])
        )
        # Send large custom properties only once. Absent optional metadata
        # supplies a default on creation and leaves existing information intact.
        defaults = {k: encoded_properties.pop(k) for k in ("confidence", "created")}
        if tags is None and "tags" not in (properties or {}):
            defaults["tags"] = encoded_properties.pop("tags")
        if links is None and "links" not in (properties or {}):
            defaults["links"] = encoded_properties.pop("links")
        records = self._execute_query(
            query,
            {
                "uuid": uuid,
                "name": name,
                "type": node_type,
                "properties": encoded_properties,
                "defaults": defaults,
            },
        )
        return str(records[0]["uuid"]) if records else uuid

    def update_node(
        self,
        uuid: str,
        properties: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Update an existing node's properties and timestamp.

        Args:
            uuid: Unique identifier of the node to update
            properties: Properties to merge into the node (optional)

        Returns:
            The uuid of the updated node

        Raises:
            ValueError: If node with uuid doesn't exist
        """
        if not uuid:
            raise ValueError("uuid cannot be empty")

        # Generate updated timestamp
        now = datetime.now(timezone.utc).isoformat()

        # Build properties to update
        update_props = {k: v for k, v in (properties or {}).items() if k not in FIELDS}
        update_props["updated"] = now
        estimate = probability((properties or {}).get("confidence"))
        query = """
        MATCH (n:Node {uuid: $uuid})
        SET n += $properties
        SET n.confidence = CASE WHEN n.confidence_alpha IS NULL
            THEN coalesce($estimate, n.confidence, 0.5)
            ELSE n.confidence END
        // A legacy record repaired without an extractor estimate has a prior
        // marker even before its first report. Keep it in sync with edits.
        SET n.confidence_prior = CASE
            WHEN n.confidence_prior IS NOT NULL AND n.confidence_alpha IS NULL
            THEN n.confidence ELSE n.confidence_prior END
        RETURN n.uuid as uuid
        """
        encoded_properties = self._encode_properties(
            cast(Mapping[str, Any], update_props)
        )
        records = self._execute_query(
            query,
            {
                "uuid": uuid,
                "properties": encoded_properties,
                "estimate": estimate,
            },
        )
        if not records:
            raise ValueError(f"Node with uuid '{uuid}' not found")
        return str(records[0]["uuid"])

    def update_current_state(
        self,
        transform: Callable[[dict[str, Any]], dict[str, Any] | None],
        *,
        source: str,
        execution_id: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Replace the current state and its edges in one managed transaction.

        The transform receives the latest accepted properties under the state
        node's write lock. It may return None to leave that state untouched.
        Validation, edge cleanup, replacement and any resulting execution link
        commit together. The returned snapshots are available only after commit.
        """
        state_id = "current_state"
        state_name = "Current State"
        state_type = "state"

        def write(
            transaction: ManagedTransaction,
        ) -> tuple[dict[str, Any], dict[str, Any] | None]:
            with self.in_transaction(transaction):
                # MERGE serializes first creation against the unique node UUID.
                # A write to the canonical UUID locks the existing node before
                # reading its properties, including when it has no state data.
                creation_token = str(uuid4())
                rows = self._execute_query(
                    """
                    MERGE (n:Node {uuid: $uuid})
                    ON CREATE SET n.__sophia_state_creation = $token
                    SET n.uuid = n.uuid
                    RETURN n.__sophia_state_creation = $token AS created
                    """,
                    {"uuid": state_id, "token": creation_token},
                )
                if len(rows) != 1:
                    raise RuntimeError("Ambiguous current state identity")
                created = rows[0]["created"] is True
                if created:
                    self._execute_query(
                        "MATCH (n:Node {uuid: $uuid}) "
                        "REMOVE n.__sophia_state_creation",
                        {"uuid": state_id},
                    )

                previous = self.get_node(state_id)
                if previous is None:
                    raise ValueError("Current state identity is not a content node")
                before = {
                    k: v for k, v in previous["properties"].items() if k not in FIELDS
                }
                state = transform(deepcopy(before))
                if state is None:
                    if created:
                        self._execute_query(
                            "MATCH (n:Node {uuid: $uuid}) DELETE n",
                            {"uuid": state_id},
                        )
                    return before, None

                # State payloads cannot change the canonical graph identity or
                # turn the content node into a reified edge.
                for key, expected in {
                    "uuid": state_id,
                    "name": state_name,
                    "type": state_type,
                }.items():
                    if key in state and state[key] != expected:
                        raise ValueError(
                            f"State property {key!r} conflicts with its identity"
                        )
                if state.get("relation") is not None:
                    raise ValueError(
                        "State property 'relation' conflicts with its identity"
                    )

                # Keep the locked node in place so concurrent replacements use
                # the same lock. Clear omitted properties and incident edges as
                # before; validation and writes still roll back together.
                if not created:
                    self._delete_incident_edges(state_id)
                    self._execute_query(
                        "MATCH (n:Node {uuid: $uuid}) "
                        "OPTIONAL MATCH (n)-[r]-() "
                        "DELETE r SET n = {uuid: $uuid}",
                        {"uuid": state_id},
                    )
                written_id = self.add_node(
                    uuid=state_id,
                    name=state_name,
                    node_type=state_type,
                    properties=state,
                    source=source,
                    derivation="observed",
                    links={"execution_id": execution_id} if execution_id else None,
                )
                if written_id != state_id:
                    raise RuntimeError("Current state replacement changed its identity")
                if execution_id is not None:
                    edge_id = self.add_edge(
                        edge_uuid=f"e_{execution_id}_results_in_state",
                        source_uuid=execution_id,
                        target_uuid=state_id,
                        relation="RESULTS_IN",
                    )
                    # add_edge also returns the requested ID when either
                    # endpoint is missing. Confirm the attachment actually
                    # exists before accepting the state transaction.
                    edge = self.get_edge(edge_id)
                    if (
                        edge is None
                        or edge["source"] != execution_id
                        or edge["target"] != state_id
                        or edge["relation"] != "RESULTS_IN"
                    ):
                        raise RuntimeError("Execution state attachment was not written")
                return before, state

        with self.driver.session(database=self.database) as session:
            return session.execute_write(write)

    def add_node_legacy(
        self,
        node_id: str,
        node_type: str,
        properties: Optional[Dict[str, Any]] = None,
    ) -> str:
        """DEPRECATED: Use add_node() with logos-standard properties.

        This method provides backward compatibility during migration.
        Maps old signature to new:
        - node_id -> uuid
        - name = properties.get("name", node_id)

        Args:
            node_id: Node identifier (maps to uuid)
            node_type: Semantic type
            properties: Additional properties

        Returns:
            The uuid of the created/updated node
        """
        import warnings

        warnings.warn(
            "add_node_legacy is deprecated, use add_node() with logos-standard properties",
            DeprecationWarning,
            stacklevel=2,
        )
        props = dict(properties) if properties else {}
        name = props.pop("name", node_id)
        return self.add_node(
            uuid=node_id,
            name=name,
            node_type=node_type,
            properties=props,
        )

    def add_edge(
        self,
        source_uuid: str,
        target_uuid: str,
        relation: str,
        edge_uuid: Optional[str] = None,
        bidirectional: bool = False,
        properties: Optional[Dict[str, Any]] = None,
        *,
        preserve_existing: bool = False,
    ) -> str:
        """Create or update a reified edge node after SHACL validation.

        The edge is stored as a node connected to source and target::

            (source)<-[:FROM]-(edge_node)-[:TO]->(target)

        Args:
            source_uuid: Source node UUID
            target_uuid: Target node UUID
            relation: Edge type (e.g., "IS_A", "CAUSES", "LOCATED_AT")
            edge_uuid: Unique identifier for the edge node (auto-generated if None)
            bidirectional: Whether the relationship is bidirectional
            properties: Additional properties on the edge node
            preserve_existing: Keep the existing claim and its provenance on reuse

        Returns:
            The UUID of the created/updated edge node
        """
        from uuid import uuid4

        edge_id = edge_uuid or str(uuid4())
        edge_data = {
            "id": edge_id,
            "source": source_uuid,
            "target": target_uuid,
            "relation": relation,
            "bidirectional": bidirectional,
            "properties": properties or {},
        }

        is_valid, errors = self._validator.validate_edge(edge_data)
        if not is_valid:
            raise ValueError(f"Edge validation failed: {'; '.join(errors)}")

        now = datetime.now(timezone.utc).isoformat()

        props: Dict[str, Any] = {
            "type": "edge",
            "relation": relation,
            "source": source_uuid,
            "target": target_uuid,
            "bidirectional": bidirectional,
            "updated_at": now,
        }
        if properties:
            encoded = self._encode_properties(cast(Mapping[str, Any], properties))
            props.update(
                {
                    k: v
                    for k, v in encoded.items()
                    if k not in FIELDS
                    and k not in props
                    and k not in ("uuid", "created_at", "__sophia_revision")
                }
            )
        estimate = prior(
            placed_by=props.get("placed_by"),
            estimate=(properties or {}).get("confidence"),
        )

        # A new proposal may reach an old edge before the background scan.
        # Separate the old extraction estimate before replacing provenance.
        query = """
        MATCH (src:Node {uuid: $source_uuid})
        MATCH (tgt:Node {uuid: $target_uuid})
        MERGE (edge:Node {source: $source_uuid, target: $target_uuid, relation: $relation})
        ON CREATE SET edge += $props, edge.uuid = $uuid, edge.created_at = $now,
                      edge.confidence = $estimate,
                      edge.name = src.name + '_' + $relation + '_' + tgt.name
        ON MATCH SET edge.confidence = CASE
            WHEN edge:WithdrawnRelationship THEN edge.confidence
            WHEN NOT $preserve AND edge.source_service = 'hermes'
                 AND edge.proposal_processing_id IS NOT NULL
                 AND edge.extraction_confidence IS NULL AND edge.confidence_prior IS NULL
                 AND $props.extraction_confidence IS NOT NULL THEN 0.5
            ELSE coalesce(edge.confidence, $estimate) END,
            edge += CASE WHEN $preserve OR edge:WithdrawnRelationship THEN {} ELSE $props END
        MERGE (edge)-[:FROM]->(src)
        MERGE (edge)-[:TO]->(tgt)
        RETURN edge.uuid AS uuid
        """
        result = self._execute_query(
            query,
            {
                "source_uuid": source_uuid,
                "target_uuid": target_uuid,
                "relation": relation,
                "props": props,
                "uuid": edge_id,
                "estimate": estimate,
                "preserve": preserve_existing,
                "now": now,
            },
        )
        # If MERGE matched an existing edge, return its UUID instead
        if result and result[0].get("uuid"):
            return str(result[0]["uuid"])
        return edge_id

    def get_node(self, uuid: str) -> Optional[Dict[str, Any]]:
        """Fetch a content node by uuid.

        Returns None for edge nodes (those with a ``relation`` property).
        """
        query = """
        MATCH (n:Node {uuid: $uuid})
        WHERE n.relation IS NULL
        RETURN n.uuid as uuid, n.name as name, n.type as type,
               properties(n) as props
        """
        records = self._execute_read(query, {"uuid": uuid})
        if not records:
            return None

        props = dict(records[0]["props"])
        # Remove standard properties from props dict
        for key in ["uuid", "name", "type"]:
            props.pop(key, None)
        props = self._decode_properties(props)
        return {
            "uuid": records[0]["uuid"],
            "name": records[0]["name"],
            "type": records[0]["type"],
            "properties": props,
        }

    def lock_content_node(self, uuid: str) -> Optional[Dict[str, Any]]:
        """Read a content node under its enclosing transaction's write lock.

        A reference map may be changed by several Sophia lives using the same
        graph. The temporary property acquires the node lock without retaining
        an extra field in the graph; the lock lasts until transaction end.
        """
        bound = _BOUND_TRANSACTION.get()
        if bound is None or bound[0] is not self:
            raise RuntimeError("content node lock requires a bound HCG transaction")
        records = self._execute_query(
            "MATCH (n:Node {uuid:$uuid}) WHERE n.relation IS NULL "
            "SET n.__sophia_binding_lock=true REMOVE n.__sophia_binding_lock "
            "RETURN n.uuid AS uuid",
            {"uuid": uuid},
        )
        if not records:
            return None
        if len(records) != 1:
            raise RuntimeError("ambiguous content node identity")
        return self.get_node(uuid)

    def find_node_by_name(self, name: str) -> Optional[Dict[str, Any]]:
        """Find a content node by exact name match.

        Returns the first matching node or None.
        """
        query = """
        MATCH (n:Node {name: $name})
        WHERE n.relation IS NULL
        RETURN n.uuid as uuid, n.name as name, n.type as type,
               properties(n) as props
        LIMIT 1
        """
        records = self._execute_read(query, {"name": name})
        if not records:
            return None

        props = dict(records[0]["props"])
        for key in ["uuid", "name", "type"]:
            props.pop(key, None)
        props = self._decode_properties(props)
        return {
            "uuid": records[0]["uuid"],
            "name": records[0]["name"],
            "type": records[0]["type"],
            "properties": props,
        }

    def get_nodes_batch(self, uuids: list[str]) -> list[dict]:
        """Fetch multiple content nodes by uuid in a single query.

        Returns a list of node dicts with keys: uuid, name, type, properties.
        Edge nodes (those with a ``relation`` property) are excluded.
        Returns an empty list when *uuids* is empty.
        """
        if not uuids:
            return []

        query = """
        MATCH (n:Node) WHERE n.uuid IN $uuids AND n.relation IS NULL
        RETURN n.uuid as uuid, n.name as name, n.type as type,
               properties(n) as props
        """
        records = self._execute_read(query, {"uuids": uuids})

        results: list[dict] = []
        for record in records:
            props = dict(record["props"])
            for key in ["uuid", "name", "type"]:
                props.pop(key, None)
            props = self._decode_properties(props)
            results.append(
                {
                    "uuid": record["uuid"],
                    "name": record["name"],
                    "type": record["type"],
                    "properties": props,
                }
            )
        return results

    def get_unique_is_a_parents(self, uuids: list[str]) -> dict[str, str]:
        """Read unique upward memberships for the requested graph nodes.

        Missing, ambiguous or inconsistent reified edges do not establish a
        parent. This lookup is independent of any bounded general edge scan.
        """
        return {
            child: parent
            for child, (parent, _) in self.get_unique_is_a_edges(uuids).items()
        }

    def get_unique_is_a_edges(
        self, uuids: list[str]
    ) -> dict[str, tuple[str, str | None]]:
        """Return one parent only for callers that require an unambiguous answer."""
        memberships, incomplete = self._read_memberships(uuids)
        return {
            child: next(iter(parents.items()))
            for child, parents in memberships.items()
            if len(parents) == 1 and child not in incomplete
        }

    def get_is_a_edges(
        self, uuids: list[str], *, strict: bool = False
    ) -> dict[str, dict[str, str | None]]:
        """Index every current direct membership by subject and parent.

        A damaged pair cannot justify choosing an arbitrary parent. Other
        intact pairs can still receive evidence. Ancestry and cycle checks
        require the complete adjacency and therefore request strict reads.
        """
        parents, incomplete = self._read_memberships(uuids)
        if strict and incomplete:
            raise RuntimeError("Inconsistent upward IS_A edge")
        return parents

    def _read_memberships(
        self, uuids: list[str]
    ) -> tuple[dict[str, dict[str, str | None]], set[str]]:
        if not uuids:
            return {}, set()
        query = """
        UNWIND $uuids AS uuid
        MATCH (src:Node {uuid:uuid})
        CALL {
            WITH src
            MATCH (edge:Node)-[:FROM]->(src)
            WHERE edge.relation = 'IS_A'
            RETURN edge
            UNION
            WITH src
            MATCH (edge:Node {source:src.uuid, relation:'IS_A'})
            WHERE edge.target IS NOT NULL
            RETURN edge
        }
        WITH src, edge WHERE NOT edge:WithdrawnRelationship
        RETURN src.uuid AS source, edge.uuid AS edge_uuid,
               CASE WHEN edge.source = src.uuid
                    AND [(edge)-[:FROM]->(n) | n.uuid] = [src.uuid]
                    AND [(edge)-[:TO]->(tgt:Node) | tgt.uuid] = [edge.target]
                    THEN edge.target ELSE null END AS target
        """
        records = self._execute_read(query, {"uuids": sorted(set(uuids))})
        parents: dict[str, dict[str, str | None]] = {}
        incomplete: set[str] = set()
        duplicates: set[tuple[str, str]] = set()
        for record in records:
            child, target = record["source"], record["target"]
            if not target:
                incomplete.add(child)
                continue
            current = parents.setdefault(child, {})
            if target in current or (child, target) in duplicates:
                incomplete.add(child)
                duplicates.add((child, target))
                current.pop(target, None)
                continue
            current[target] = record.get("edge_uuid")
        return {key: value for key, value in parents.items() if value}, incomplete

    def get_ancestors(self, uuid: str) -> set[str]:
        """Traverse each reachable parent once, including converging paths."""
        visited = {uuid}
        frontier = {uuid}
        while frontier:
            parents = self.get_is_a_edges(sorted(frontier), strict=True)
            frontier = {p for values in parents.values() for p in values} - visited
            visited.update(frontier)
        return visited - {uuid}

    def get_members_of_type(
        self, type_uuid: str, *, instances_only: bool = False
    ) -> list[dict]:
        """Fetch content nodes that are members of *type_uuid* via an IS_A edge.

        Membership is the instance->type ``IS_A`` edge (entity -> type): an
        entity is a member of type ``T`` iff a reified edge node
        ``{relation: 'IS_A'}`` has its ``:FROM`` pointing at the entity and
        its ``:TO`` pointing at ``T``. This single Cypher query joins through
        that edge directly, so there is no uuid round-trip.

        Membership is the instance->type ``IS_A`` edge; the former
        ``type_uuid``-property scan has been removed. Returns node dicts with
        the standard ``uuid``/``name``/``type``/``properties`` shape; there is
        no top-level ``type_uuid`` key because membership is the edge now.

        Calling this with a REALM-ROOT uuid yields the drainage pool of
        that realm. Instance clustering requests only leaves, since any member
        with incoming IS_A edges already represents a type and its subtree.
        """
        # Anchor on the type's uuid (the UNIQUE-constraint index) and walk the
        # INCOMING :TO -> edge -> :FROM, so the plan is O(this type's members),
        # not a scan of every IS_A edge graph-wide. Leading with
        # (:Node&!WithdrawnRelationship {relation:'IS_A'}) would let the planner use the broad
        # Node.relation index and scan ALL IS_A edges -- the membership read must
        # stay anchored on the uuid seek (the only type_uuid index that exists is
        # the uniqueness constraint on Node.uuid; there is no type_uuid index).
        query = """
        MATCH (:Node {uuid: $type_uuid})<-[:TO]-(edge:Node&!WithdrawnRelationship {relation: 'IS_A'})-[:FROM]->(m:Node)
        WHERE m.relation IS NULL
        """
        if instances_only:
            query += """
            AND NOT EXISTS { MATCH (m)<-[:TO]-(:Node&!WithdrawnRelationship {relation: 'IS_A'}) }
            """
        query += """
        RETURN m.uuid as uuid, m.name as name, m.type as type,
               properties(m) as props
        """
        records = self._execute_read(query, {"type_uuid": type_uuid})

        results: list[dict] = []
        for record in records:
            props = dict(record["props"])
            for key in ["uuid", "name", "type"]:
                props.pop(key, None)
            props = self._decode_properties(props)
            results.append(
                {
                    "uuid": record["uuid"],
                    "name": record["name"],
                    "type": record["type"],
                    "properties": props,
                }
            )
        return results

    def find_nodes_by_names(self, names: list[str]) -> dict[str, dict]:
        """Find multiple content nodes by exact name match in a single query.

        Returns a dict mapping each name to its first matching node dict.
        Edge nodes (those with a ``relation`` property) are excluded.
        Returns an empty dict when *names* is empty.
        """
        if not names:
            return {}

        query = """
        MATCH (n:Node) WHERE n.name IN $names AND n.relation IS NULL
        RETURN n.uuid as uuid, n.name as name, n.type as type,
               properties(n) as props
        """
        records = self._execute_read(query, {"names": names})

        results: dict[str, dict] = {}
        for record in records:
            name = record["name"]
            if name in results:
                continue  # keep first match per name
            props = dict(record["props"])
            for key in ["uuid", "name", "type"]:
                props.pop(key, None)
            props = self._decode_properties(props)
            results[name] = {
                "uuid": record["uuid"],
                "name": name,
                "type": record["type"],
                "properties": props,
            }
        return results

    def get_edge(self, edge_id: str) -> Optional[Dict[str, Any]]:
        """Fetch a reified edge node by UUID.

        Queries an edge node (has ``relation`` property) and resolves its
        source/target via :FROM/:TO structural relationships.
        """
        query = """
        MATCH (edge:Node {uuid: $uuid})
        WHERE edge.relation IS NOT NULL
        OPTIONAL MATCH (edge)-[:FROM]->(src:Node)
        OPTIONAL MATCH (edge)-[:TO]->(tgt:Node)
        RETURN edge.uuid as id, edge:WithdrawnRelationship AS withdrawn,
               edge.source as source,
               edge.target as target,
               edge.relation as relation,
               edge.bidirectional as bidirectional,
               properties(edge) as props
        """
        records = self._execute_read(query, {"uuid": edge_id})
        if not records:
            return None

        props = dict(records[0]["props"])
        # Remove structural properties from the extra-props dict
        for key in [
            "uuid",
            "name",
            "type",
            "relation",
            "source",
            "target",
            "bidirectional",
            "created_at",
            "updated_at",
        ]:
            props.pop(key, None)
        props = self._decode_properties(props)
        return {
            "id": records[0]["id"],
            "withdrawn": bool(records[0].get("withdrawn")),
            "revision": props.pop("__sophia_revision", None),
            "source": records[0]["source"],
            "target": records[0]["target"],
            "relation": records[0]["relation"],
            "bidirectional": bool(records[0].get("bidirectional", False)),
            "properties": props,
        }

    def query_neighbors(self, uuid: str) -> List[Dict[str, Any]]:
        """Return unique content-node neighbors connected via edge nodes.

        Traverses outgoing edges (node is source) and incoming edges
        (node is target) through reified edge nodes.
        """
        query = """
        MATCH (n:Node {uuid: $uuid})
        CALL {
            WITH n
            MATCH (n)<-[:FROM]-(:Node&!WithdrawnRelationship)-[:TO]->(neighbor:Node)
            RETURN neighbor
            UNION
            WITH n
            MATCH (n)<-[:TO]-(:Node&!WithdrawnRelationship)-[:FROM]->(neighbor:Node)
            RETURN neighbor
        }
        WITH neighbor WHERE neighbor.relation IS NULL AND neighbor.uuid <> $uuid
        RETURN DISTINCT neighbor.uuid as uuid, neighbor.name as name,
               neighbor.type as type, properties(neighbor) as props
        """
        records = self._execute_read(query, {"uuid": uuid})
        neighbors: List[Dict[str, Any]] = []
        for record in records:
            props = dict(record["props"])
            for key in ["uuid", "name", "type"]:
                props.pop(key, None)
            props = self._decode_properties(props)
            neighbors.append(
                {
                    "uuid": record["uuid"],
                    "name": record["name"],
                    "type": record["type"],
                    "properties": props,
                }
            )
        return neighbors

    def query_edges_from(
        self, uuid: str, *, include_withdrawn: bool = False
    ) -> List[Dict[str, Any]]:
        """Return outgoing reified edges where the node is the source."""
        query = """
        MATCH (edge:Node)-[:FROM]->(src:Node {uuid: $uuid})
        WHERE edge.relation IS NOT NULL AND ($history OR NOT edge:WithdrawnRelationship)
        OPTIONAL MATCH (edge)-[:TO]->(tgt:Node)
        RETURN edge.uuid as id, edge:WithdrawnRelationship AS withdrawn,
               edge.source as source,
               edge.target as target,
               edge.relation as relation,
               edge.bidirectional as bidirectional,
               properties(edge) as props
        """
        records = self._execute_read(
            query, {"uuid": uuid, "history": include_withdrawn}
        )
        edges: List[Dict[str, Any]] = []
        for record in records:
            props = dict(record["props"])
            for key in [
                "uuid",
                "name",
                "type",
                "relation",
                "source",
                "target",
                "bidirectional",
                "created_at",
                "updated_at",
                "__sophia_revision",
            ]:
                props.pop(key, None)
            props = self._decode_properties(props)
            edges.append(
                {
                    "id": record["id"],
                    **({"withdrawn": True} if record.get("withdrawn") else {}),
                    "source": record["source"],
                    "target": record["target"],
                    "relation": record["relation"],
                    "bidirectional": bool(record.get("bidirectional", False)),
                    "properties": props,
                }
            )
        return edges

    # ------------------------------------------------------------------
    # Scoped / de-reified queries (apollo-cli + explorer ask sophia for these)
    # ------------------------------------------------------------------
    def get_relation_vocabulary(self) -> dict[str, dict[str, int]]:
        """Count descriptive graph edges for Hermes, excluding structural typing."""
        rows = self._execute_read(
            """
            MATCH (e:Node&!WithdrawnRelationship {type: 'edge'})
            WHERE e.relation IS NOT NULL AND NOT e.relation IN $reserved
            RETURN e.relation AS relation, count(*) AS edge_count
            """,
            {"reserved": ["IS_A", "INSTANCE_OF", "SUBTYPE_OF"]},
        )
        return {
            row["relation"]: {"edge_count": row["edge_count"]}
            for row in rows
            if row["relation"]
        }

    def get_graph_stats(self) -> Dict[str, Any]:
        """Graph size: content nodes vs reified edge-nodes, types, predicates.

        Lets a client size the graph (content = the logical graph; edge-nodes =
        the reified predicate/IS_A edges) before fetching any of it.
        """
        totals = self._execute_read(
            """
            MATCH (n:Node&!WithdrawnRelationship)
            RETURN count(n) AS total,
                   count(CASE WHEN n.relation IS NULL THEN 1 END) AS content,
                   count(CASE WHEN n.relation IS NOT NULL THEN 1 END) AS edges
            """,
            {},
        )
        type_rows = self._execute_read(
            "MATCH (t:Node) WHERE t.type = 'type_definition' RETURN count(t) AS c", {}
        )
        by_realm = {
            r["realm"]: r["c"]
            for r in self._execute_read(
                "MATCH (n:Node) WHERE n.relation IS NULL AND n.type IS NOT NULL "
                "RETURN n.type AS realm, count(n) AS c ORDER BY c DESC",
                {},
            )
        }
        top_predicates = {
            r["rel"]: r["c"]
            for r in self._execute_read(
                "MATCH (n:Node&!WithdrawnRelationship) WHERE n.relation IS NOT NULL "
                "RETURN n.relation AS rel, count(n) AS c ORDER BY c DESC LIMIT 20",
                {},
            )
        }
        # Typing coverage: how many content nodes are typed under a SPECIFIC
        # type (not just a bare realm) -- i.e. actually classified vs parked.
        realms = ["entity", "concept", "process", "node", "root"]
        cov = self._execute_read(
            """
            MATCH (n:Node) WHERE n.relation IS NULL
            WITH n,
              size([ (n)<-[:FROM]-(:Node&!WithdrawnRelationship {relation:'IS_A'})-[:TO]->(t:Node)
                     WHERE NOT t.name IN $realms | 1 ]) AS specific,
              size([ (n)<-[:FROM]-(:Node&!WithdrawnRelationship {relation:'IS_A'})-[:TO]->(t:Node)
                     WHERE t.name IN $realms | 1 ]) AS realm
            RETURN count(n) AS total,
                   sum(CASE WHEN specific > 0 THEN 1 ELSE 0 END) AS classified,
                   sum(CASE WHEN specific = 0 AND realm > 0 THEN 1 ELSE 0 END) AS parked
            """,
            {"realms": realms},
        )
        return {
            "total_nodes": totals[0]["total"] if totals else 0,
            "content_nodes": totals[0]["content"] if totals else 0,
            "edge_nodes": totals[0]["edges"] if totals else 0,
            "type_definitions": type_rows[0]["c"] if type_rows else 0,
            "content_classified": cov[0]["classified"] if cov else 0,
            "content_parked": cov[0]["parked"] if cov else 0,
            "by_realm": by_realm,
            "top_predicates": top_predicates,
        }

    def get_all_type_definitions(self) -> list[dict[str, Any]]:
        """Count active memberships even with a pre-withdrawal Foundry client."""
        rows = self._execute_read(
            """
            MATCH (e:Node&!WithdrawnRelationship {relation:'IS_A'})-[:TO]->(t:Node)
            WHERE t.relation IS NULL
            RETURN t.name AS name, t.uuid AS uuid, t, count(DISTINCT e) AS member_count
            ORDER BY name
            """
        )
        return [
            {
                "uuid": row["uuid"],
                "name": row["name"],
                "properties": {
                    **self._parse_node_to_dict(row["t"]),
                    "member_count": row["member_count"],
                },
            }
            for row in rows
        ]

    def get_type_summaries(self, limit: int = 500) -> List[Dict[str, Any]]:
        """The positional type layer: any node something IS_A's, with its member
        count and all direct parents. The singular field is valid only for one."""
        records = self._execute_read(
            """
            MATCH (isa:Node&!WithdrawnRelationship {relation:'IS_A'})-[:TO]->(t:Node)
            WITH t, count(DISTINCT isa) AS member_count
            OPTIONAL MATCH (t)<-[:FROM]-(:Node&!WithdrawnRelationship {relation:'IS_A'})-[:TO]->(parent:Node)
            WITH DISTINCT t, member_count, parent ORDER BY parent.name, parent.uuid
            WITH t, member_count, collect(parent.name) AS parents
            RETURN t.uuid AS uuid, t.name AS name, member_count,
                   parents, CASE WHEN size(parents) = 1 THEN parents[0] END AS parent
            ORDER BY member_count DESC, name
            LIMIT $limit
            """,
            {"limit": limit},
        )
        return [
            {
                "uuid": r["uuid"],
                "name": r["name"],
                "member_count": r["member_count"],
                "parent": r["parent"],
                "parents": r["parents"],
            }
            for r in records
        ]

    def get_neighborhood(
        self, uuid: str, depth: int = 1, limit: int = 100
    ) -> Dict[str, Any]:
        """De-reified logical neighborhood of a node, scoped by depth + limit.

        Edge-nodes carry ``source``/``target``/``relation`` props, so logical
        edges (src --predicate--> tgt) come back directly; a depth-bounded BFS
        keeps the payload small no matter the graph size.
        """
        depth = max(1, min(depth, 4))
        node_uuids = {uuid}
        edges: Dict[str, Dict[str, Any]] = {}
        frontier = [uuid]
        seen: set = set()
        for _ in range(depth):
            roots = [r for r in frontier if r not in seen]
            seen.update(roots)
            if not roots or len(node_uuids) >= limit:
                break
            records = self._execute_read(
                """
                UNWIND $roots AS rid
                MATCH (e:Node&!WithdrawnRelationship)
                WHERE e.relation IS NOT NULL AND (e.source = rid OR e.target = rid)
                RETURN DISTINCT e.uuid AS id, e.source AS source,
                       e.target AS target, e.relation AS relation
                """,
                {"roots": roots},
            )
            next_frontier: List[str] = []
            for r in records:
                edges[r["id"]] = {
                    "id": r["id"],
                    "source": r["source"],
                    "target": r["target"],
                    "relation": r["relation"],
                }
                for endpoint in (r["source"], r["target"]):
                    if (
                        endpoint
                        and endpoint not in node_uuids
                        and len(node_uuids) < limit
                    ):
                        node_uuids.add(endpoint)
                        next_frontier.append(endpoint)
            frontier = next_frontier

        nodes = self.get_nodes_batch(list(node_uuids))
        present = {n["uuid"] for n in nodes}
        kept_edges = [
            e
            for e in edges.values()
            if e["source"] in present and e["target"] in present
        ]
        return {
            "nodes": nodes,
            "edges": kept_edges,
            "metadata": {
                "root": uuid,
                "depth": depth,
                "reified": False,
                "node_count": len(nodes),
                "edge_count": len(kept_edges),
            },
        }

    def search_nodes(self, query: str, limit: int = 25) -> List[Dict[str, Any]]:
        """Find content nodes by name (or exact uuid) -- entry points for a UI."""
        q = (query or "").strip()
        if not q:
            return []
        records = self._execute_read(
            """
            CALL {
                MATCH (n:Node) WHERE n.relation IS NULL AND n.uuid = $q
                RETURN n
                UNION
                MATCH (n:Node)
                WHERE n.relation IS NULL AND n.name IS NOT NULL
                  AND toLower(n.name) CONTAINS toLower($q)
                RETURN n
            }
            RETURN n.uuid AS uuid, n.name AS name, n.type AS type
            ORDER BY n.name
            LIMIT $limit
            """,
            {"q": q, "limit": limit},
        )
        return [
            {"uuid": r["uuid"], "name": r["name"], "type": r["type"]} for r in records
        ]

    def list_all_nodes(
        self,
        node_type: Optional[str] = None,
        limit: int = 1000,
    ) -> List[Dict[str, Any]]:
        """Return all content nodes in the graph, optionally filtered by type.

        Edge nodes (those with a ``relation`` property) are excluded.

        Args:
            node_type: Optional filter by node type
            limit: Maximum number of nodes to return (default 1000)

        Returns:
            List of node dictionaries with uuid, name, type, properties
        """
        if node_type:
            query = """
            MATCH (n:Node {type: $node_type})
            WHERE n.relation IS NULL
            RETURN n.uuid as uuid, n.name as name, n.type as type,
                   properties(n) as props
            LIMIT $limit
            """
            records = self._execute_read(
                query, {"node_type": node_type, "limit": limit}
            )
        else:
            query = """
            MATCH (n:Node)
            WHERE n.relation IS NULL
            RETURN n.uuid as uuid, n.name as name, n.type as type,
                   properties(n) as props
            LIMIT $limit
            """
            records = self._execute_read(query, {"limit": limit})

        nodes: List[Dict[str, Any]] = []
        for record in records:
            props = dict(record["props"])
            # Remove standard properties from props dict
            for key in ["uuid", "name", "type"]:
                props.pop(key, None)
            props = self._decode_properties(props)
            nodes.append(
                {
                    "uuid": record["uuid"],
                    "name": record["name"],
                    "type": record["type"],
                    "properties": props,
                }
            )
        return nodes

    def list_all_edges(
        self,
        relation_type: Optional[str] = None,
        source_uuid: Optional[str] = None,
        target_uuid: Optional[str] = None,
        limit: int = 1000,
    ) -> List[Dict[str, Any]]:
        """Return all reified edge nodes in the graph with optional filters.

        Args:
            relation_type: Optional filter by relation type
            source_uuid: Optional filter by source node uuid
            target_uuid: Optional filter by target node uuid
            limit: Maximum number of edges to return (default 1000)

        Returns:
            List of edge dictionaries with id, source, target, relation, properties
        """
        # Build query with optional filters
        conditions = ["edge.relation IS NOT NULL", "NOT edge:WithdrawnRelationship"]
        params: Dict[str, Any] = {"limit": limit}

        if relation_type:
            conditions.append("edge.relation = $relation_type")
            params["relation_type"] = relation_type
        if source_uuid:
            conditions.append("edge.source = $source_uuid")
            params["source_uuid"] = source_uuid
        if target_uuid:
            conditions.append("edge.target = $target_uuid")
            params["target_uuid"] = target_uuid

        where_clause = "WHERE " + " AND ".join(conditions)

        query = f"""
        MATCH (edge:Node)
        {where_clause}
        RETURN edge.uuid as id,
               edge.source as source,
               edge.target as target,
               edge.relation as relation,
               edge.bidirectional as bidirectional,
               properties(edge) as props
        LIMIT $limit
        """
        records = self._execute_read(query, params)

        edges: List[Dict[str, Any]] = []
        for record in records:
            props = dict(record["props"])
            for key in [
                "uuid",
                "name",
                "type",
                "relation",
                "source",
                "target",
                "bidirectional",
                "created_at",
                "updated_at",
                "__sophia_revision",
            ]:
                props.pop(key, None)
            props = self._decode_properties(props)
            edges.append(
                {
                    "id": record["id"],
                    "source": record["source"],
                    "target": record["target"],
                    "relation": record["relation"],
                    "bidirectional": bool(record.get("bidirectional", False)),
                    "properties": props,
                }
            )
        return edges

    def get_subgraph(self, node_uuids: List[str]) -> Dict[str, List[Dict[str, Any]]]:
        """Return nodes and connecting edge nodes for the given UUIDs.

        Args:
            node_uuids: List of content-node UUIDs to include

        Returns:
            Dict with ``"nodes"`` and ``"edges"`` lists
        """
        if not node_uuids:
            return {"nodes": [], "edges": []}

        # Fetch the content nodes
        nodes_query = """
        MATCH (n:Node)
        WHERE n.uuid IN $uuids AND n.relation IS NULL
        RETURN n.uuid as uuid, n.name as name, n.type as type,
               properties(n) as props
        """
        node_records = self._execute_read(nodes_query, {"uuids": node_uuids})

        nodes: List[Dict[str, Any]] = []
        for record in node_records:
            props = dict(record["props"])
            for key in ["uuid", "name", "type"]:
                props.pop(key, None)
            props = self._decode_properties(props)
            nodes.append(
                {
                    "uuid": record["uuid"],
                    "name": record["name"],
                    "type": record["type"],
                    "properties": props,
                }
            )

        # Fetch edge nodes where both source and target are in the set
        edges_query = """
        MATCH (edge:Node&!WithdrawnRelationship)
        WHERE edge.relation IS NOT NULL
          AND edge.source IN $uuids
          AND edge.target IN $uuids
        RETURN edge.uuid as id,
               edge.source as source,
               edge.target as target,
               edge.relation as relation,
               edge.bidirectional as bidirectional,
               properties(edge) as props
        """
        edge_records = self._execute_read(edges_query, {"uuids": node_uuids})

        edges: List[Dict[str, Any]] = []
        for record in edge_records:
            props = dict(record["props"])
            for key in [
                "uuid",
                "name",
                "type",
                "relation",
                "source",
                "target",
                "bidirectional",
                "created_at",
                "updated_at",
                "__sophia_revision",
            ]:
                props.pop(key, None)
            props = self._decode_properties(props)
            edges.append(
                {
                    "id": record["id"],
                    "source": record["source"],
                    "target": record["target"],
                    "relation": record["relation"],
                    "bidirectional": bool(record.get("bidirectional", False)),
                    "properties": props,
                }
            )

        return {"nodes": nodes, "edges": edges}

    def _delete_incident_edges(self, uuid: str) -> None:
        """Delete reified edge nodes referencing this UUID."""
        cleanup_query = """
        MATCH (edge:Node)
        WHERE edge.relation IS NOT NULL
          AND (edge.source = $uuid OR edge.target = $uuid)
        DETACH DELETE edge
        """
        self._execute_query(cleanup_query, {"uuid": uuid})

    def delete_node(self, uuid: str) -> bool:
        """Delete a content node, its edge nodes, and all relationships."""
        self._delete_incident_edges(uuid)

        # Then delete the content node itself
        query = """
        MATCH (n:Node {uuid: $uuid})
        DETACH DELETE n
        RETURN count(n) as deleted
        """
        records = self._execute_query(query, {"uuid": uuid})
        deleted = records[0]["deleted"] if records else 0
        return bool(deleted)

    def delete_edge(self, edge_uuid: str) -> bool:
        """Delete a reified edge by its uuid.

        Edges are stored as ``:Node`` records (see :meth:`add_edge`), so
        removing an edge is just :meth:`delete_node` on the edge's uuid. This
        wrapper names the intent at the call site -- e.g. dropping a stale
        ``IS_A`` edge when a member is retyped (#149 review).
        """
        return self.delete_node(edge_uuid)

    def delete_edges_between(
        self, source_uuid: str, target_uuid: str, relation: str
    ) -> int:
        """Delete every reified edge matching (source, target, relation).

        A fallback for callers that must drop a specific edge but lack its
        uuid -- e.g. an edge persisted without one. :meth:`add_edge` MERGEs on
        exactly this triple, so at most one edge normally matches. Returns the
        number of edge nodes removed.

        Reified edges share the ``:Node`` label with content nodes, so we keep
        the ``relation IS NOT NULL`` discriminator used by every other
        edge-selecting query (e.g. :meth:`query_edges_from`). It is redundant
        while ``$relation`` is non-null but enforces the house invariant and
        guards a future caller that might pass ``None``.
        """
        query = """
        MATCH (edge:Node)
        WHERE edge.relation IS NOT NULL
          AND edge.source = $source
          AND edge.target = $target
          AND edge.relation = $relation
        DETACH DELETE edge
        RETURN count(edge) AS deleted
        """
        records = self._execute_query(
            query,
            {"source": source_uuid, "target": target_uuid, "relation": relation},
        )
        deleted = records[0]["deleted"] if records else 0
        return int(deleted)

    def clear_all(self) -> None:
        """Remove all nodes/edges from the graph."""
        self._execute_query("MATCH (n) DETACH DELETE n")
        logger.info("Cleared all nodes and edges from Neo4j")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _is_primitive(value: Any) -> bool:
        return isinstance(value, (str, int, float, bool))

    def _encode_properties(self, properties: Mapping[str, Any]) -> Dict[str, Any]:
        encoded: Dict[str, Any] = {}
        for key, value in (properties or {}).items():
            encoded[key] = self._encode_value(value)
        return encoded

    def _encode_value(self, value: Any) -> Any:
        if self._is_primitive(value):
            return value

        if isinstance(value, Sequence) and not isinstance(
            value, (str, bytes, bytearray)
        ):
            sanitized: List[Any] = []
            for item in value:
                if self._is_primitive(item):
                    sanitized.append(item)
                else:
                    return self._JSON_SENTINEL + json.dumps(value)
            return sanitized

        return self._JSON_SENTINEL + json.dumps(value)

    def _decode_properties(self, properties: Mapping[str, Any]) -> Dict[str, Any]:
        decoded: Dict[str, Any] = {}
        for key, value in properties.items():
            if key in (REPORTS, "confidence_source_for"):
                continue
            decoded[key] = self._decode_value(value)
        return decoded

    def _decode_value(self, value: Any) -> Any:
        if isinstance(value, str) and value.startswith(self._JSON_SENTINEL):
            json_payload = value[len(self._JSON_SENTINEL) :]
            try:
                return json.loads(json_payload)
            except json.JSONDecodeError:
                logger.warning("Failed to decode JSON payload for value: %s", value)
                return json_payload

        if isinstance(value, list):
            return [self._decode_value(item) for item in value]

        return value

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def health_check(self, *, probe_milvus: bool = True) -> Dict[str, bool]:
        """Return a simple component health summary."""
        neo4j_ok = False
        try:
            with self._session() as session:
                result = session.run("RETURN 1 as ok")
                record = result.single()
                neo4j_ok = bool(record and record["ok"] == 1)
        except Exception as exc:  # pragma: no cover - defensive logging
            logger.warning("Neo4j health check failed: %s", exc)

        if not probe_milvus:
            return {"neo4j": neo4j_ok, "milvus": False}

        milvus_ok = False
        if milvus_connections is not None and self._milvus_host and self._milvus_port:
            # Concurrent thread-pool probes must own distinct connection aliases.
            alias = f"sophia-health-{uuid4().hex}"
            try:
                milvus_connections.connect(
                    alias=alias,
                    host=self._milvus_host,
                    port=str(self._milvus_port),
                    timeout=2.0,
                )
                milvus_ok = True
            except Exception as exc:  # pragma: no cover - diagnostics only
                logger.warning("Milvus health check failed: %s", exc)
            finally:
                with suppress(Exception):
                    milvus_connections.remove_connection(alias)
        elif self._milvus_host or self._milvus_port:
            logger.debug(
                "Skipping Milvus health check (pymilvus unavailable: %s)",
                milvus_connections is None,
            )
            milvus_ok = milvus_connections is None
        else:
            # Milvus not configured; treat as healthy for environments that
            # only require Neo4j (avoids perpetual degraded status).
            milvus_ok = True

        return {"neo4j": neo4j_ok, "milvus": milvus_ok}
