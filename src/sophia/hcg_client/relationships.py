"""Edits to individual, directed HCG assertions and their durable history.

Neo4j owns serialization, identity and the change record. Deciding what a piece
of evidence means belongs to the caller. An objection alone never removes a
link or spends another confidence vote.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

if TYPE_CHECKING:
    from sophia.hcg_client.client import HCGClient


class StaleRelationship(RuntimeError):
    """The endpoints, the inspected edge or the evidence changed before commit."""


class HierarchyCycle(ValueError):
    """The proposed IS_A direction would introduce a cycle."""


@dataclass(frozen=True)
class Relationship:
    source: str
    relation: str
    target: str

    def __post_init__(self) -> None:
        if not all(
            isinstance(k, str) and k.strip()
            for k in (self.source, self.relation, self.target)
        ):
            raise ValueError("A relationship requires two endpoints and a predicate")

    @classmethod
    def of(cls, edge: dict[str, Any]) -> Relationship:
        return cls(edge["source"], edge["relation"], edge["target"])


@dataclass(frozen=True)
class Evidence:
    """Pointers back to original occurrences, never votes derived from a review."""

    reason: str
    origin: str | None = None
    trigger: tuple[str, str, str, str] | None = None
    supporting: tuple[str, ...] = ()
    opposing: tuple[str, ...] = ()


Operation = Literal["assert", "challenge", "withdraw"]


@dataclass(frozen=True)
class Change:
    """A committed fact about the graph, including the material seen at edit time."""

    event_id: str
    occurred_at: str
    claim: Relationship
    edge: str
    operation: Operation
    evidence: Evidence
    nodes: dict[str, dict[str, str]] = field(default_factory=dict)

    @classmethod
    def load(cls, payload: str) -> Change:
        data = json.loads(payload)
        raw = data.pop("evidence")
        for key in ("trigger", "supporting", "opposing"):
            if raw.get(key) is not None:
                raw[key] = tuple(raw[key])
        return cls(
            claim=Relationship(**data.pop("claim")), evidence=Evidence(**raw), **data
        )


@dataclass(frozen=True)
class Outcome:
    edge: str
    changed: bool = False
    retired_parent: str | None = None


class Relationships:
    """The transactional boundary for maintenance. No external calls in retries."""

    def __init__(self, hcg: HCGClient) -> None:
        self.hcg = hcg

    def _lock(self, uuids: set[str]) -> dict[str, dict[str, str]]:
        # Neo4j takes a write lock until commit even after the temporary
        # property is removed. Lock in stable order, including evidence.
        rows = self.hcg._execute_read(
            """
            UNWIND $ids AS id
            MATCH (n:Node {uuid: id})
            WITH n ORDER BY n.uuid
            SET n.__sophia_relationship_lock = true
            REMOVE n.__sophia_relationship_lock
            RETURN n.uuid AS uuid, n.name AS name, n.type AS type
            """,
            {"ids": sorted(uuids)},
        )
        if len(rows) != len(uuids) or {r["uuid"] for r in rows} != uuids:
            raise StaleRelationship("Missing or duplicate endpoint")
        return {row["uuid"]: row for row in rows}

    def _guard_cycle(self, claim: Relationship) -> None:
        # Every writer locks its source. Lock each reachable frontier before
        # reading it, so even concurrent grafts on disjoint branches serialize.
        seen: set[str] = set()
        frontier = {claim.target}
        while frontier:
            if claim.source in frontier:
                raise HierarchyCycle("IS_A cycle")
            self._lock(frontier)
            seen.update(frontier)
            parents = self.hcg.get_is_a_edges(sorted(frontier), strict=True)
            frontier = {p for values in parents.values() for p in values} - seen

    def read(self, claim: Relationship) -> dict[str, Any] | None:
        """Read one exact pair, including its history state, or fail closed."""
        rows = self.hcg._execute_read(
            """
            CALL {
                MATCH (e:Node {source:$source, relation:$relation, target:$target})
                RETURN e
                UNION
                MATCH (:Node {uuid:$source})<-[:FROM]-(e:Node {relation:$relation})-[:TO]->(:Node {uuid:$target})
                RETURN e
            }
            RETURN e.uuid AS id,
                   [(e)-[:FROM]->(s) | s.uuid] AS sources,
                   [(e)-[:TO]->(t) | t.uuid] AS targets
            LIMIT 2
            """,
            asdict(claim),
        )
        if not rows:
            return None
        if (
            len(rows) != 1
            or not rows[0]["id"]
            or rows[0]["sources"] != [claim.source]
            or rows[0]["targets"] != [claim.target]
        ):
            raise StaleRelationship("Ambiguous or incomplete relationship")
        edge = self.hcg.get_edge(rows[0]["id"])
        if not edge or Relationship.of(edge) != claim:
            raise StaleRelationship("Relationship identity changed")
        return edge

    def _verify(self, expected: dict[str, Any]) -> dict[str, Any]:
        if not expected.get("id"):
            raise StaleRelationship("An exact edge identity is required")
        self._lock({expected["id"]})
        current = self.read(Relationship.of(expected))
        if current != expected or current is None or current.get("withdrawn"):
            raise StaleRelationship("Inspected relationship changed")
        return current

    def _record(self, change: Change, life_id: str | None) -> None:
        rows = self.hcg._execute_read(
            """
            MATCH (e:Node {uuid:$edge})
            FOREACH (_ IN CASE WHEN $operation='withdraw' THEN [1] ELSE [] END |
                SET e:WithdrawnRelationship)
            FOREACH (_ IN CASE WHEN $operation='assert' THEN [1] ELSE [] END |
                REMOVE e:WithdrawnRelationship)
            SET e.__sophia_revision = $id
            CREATE (c:SophiaRelationshipChange {
                event_id:$id, edge:$edge, occurred_at:$time, operation:$operation,
                origin:$origin, payload:$payload, life_id:$life, pending:$pending
            })
            RETURN c.event_id AS id
            """,
            {
                "id": change.event_id,
                "time": change.occurred_at,
                "edge": change.edge,
                "operation": change.operation,
                "origin": change.evidence.origin,
                "life": life_id,
                "pending": life_id is not None,
                "payload": json.dumps(asdict(change), sort_keys=True),
            },
        )
        if len(rows) != 1:
            raise StaleRelationship("Could not record relationship change")

    def has_origin(self, edge: str, origin: str) -> bool:
        """Avoid re-reviewing the same evidence. Check again under the write lock."""
        return bool(
            self.hcg._execute_read(
                """
            MATCH (c:SophiaRelationshipChange {edge:$edge, origin:$origin})
            RETURN c.event_id LIMIT 1
            """,
                {"edge": edge, "origin": origin},
            )
        )

    def apply(
        self,
        claim: Relationship,
        operation: Operation,
        evidence: Evidence,
        *,
        expected: dict[str, Any] | None = None,
        replace: dict[str, Any] | None = None,
        prerequisites: tuple[dict[str, Any], ...] = (),
        properties: dict[str, Any] | None = None,
        bidirectional: bool = False,
        life_id: str | None = None,
    ) -> Outcome:
        """Assert independently, contest, or withdraw a specifically observed edge.

        Replacing a named membership pairs its withdrawal with the assertion in
        this transaction. It never selects a previous parent by traversal order.
        """
        if (
            operation not in ("assert", "challenge", "withdraw")
            or not evidence.reason.strip()
        ):
            raise ValueError("An operation and an evidence reason are required")
        if bidirectional and claim.relation == "IS_A":
            raise ValueError("IS_A has a direction")
        if operation != "assert" and (not expected or not evidence.origin):
            raise ValueError(
                "A challenge or withdrawal requires the inspected edge and its evidence origin"
            )
        if expected and Relationship.of(expected) != claim:
            raise ValueError("The inspected edge does not match the claim")
        if replace is not None and (
            operation != "assert"
            or claim.relation != "IS_A"
            or replace["source"] != claim.source
            or replace["relation"] != claim.relation
            or replace["target"] == claim.target
        ):
            raise ValueError(
                "Replacement requires two distinct memberships of the same subject"
            )

        def write() -> Outcome:
            keys = {claim.source, claim.target}
            if replace:
                keys.add(replace["target"])
            if evidence.trigger:
                keys.update((evidence.trigger[0], evidence.trigger[2]))
            nodes = self._lock(keys)
            current = self.read(claim)
            if current:
                self._lock({current["id"]})
                current = self.read(claim)
            if (
                current
                and evidence.origin
                and self.has_origin(current["id"], evidence.origin)
            ):
                return Outcome(current["id"])
            if expected is not None:
                self._verify(expected)
            for prerequisite in prerequisites:
                self._verify(prerequisite)
            if replace:
                self._verify(replace)
            if operation == "assert":
                if current and current.get("withdrawn") and not evidence.origin:
                    raise StaleRelationship(
                        "Restoring a withdrawn assertion requires fresh evidence"
                    )
                if not current or current.get("withdrawn"):
                    if claim.relation == "IS_A":
                        self._guard_cycle(claim)
                    if not current:
                        added = self.hcg.add_edge(
                            claim.source,
                            claim.target,
                            claim.relation,
                            properties=properties,
                            preserve_existing=True,
                            bidirectional=bidirectional,
                        )
                        current = self.read(claim)
                        if not current or current["id"] != added:
                            raise StaleRelationship("Assertion was not persisted")
                elif not evidence.origin and not replace:
                    return Outcome(current["id"])
            if not current:
                raise StaleRelationship("Relationship no longer exists")

            def record(
                edge: dict[str, Any], action: Operation, reason: Evidence
            ) -> None:
                self._record(
                    Change(
                        str(uuid4()),
                        datetime.now(UTC).isoformat(),
                        Relationship.of(edge),
                        edge["id"],
                        action,
                        reason,
                        nodes,
                    ),
                    life_id,
                )

            if replace:
                # Evidence for a new parent is not a report about the old one.
                record(
                    replace,
                    "withdraw",
                    Evidence(
                        "membership_replaced",
                        origin=evidence.origin or current["id"],
                        trigger=(
                            claim.source,
                            claim.relation,
                            claim.target,
                            current["id"],
                        ),
                    ),
                )
            record(current, operation, evidence)
            if operation == "assert" and current.get("withdrawn") and properties:
                # Ordinary upserts cannot touch a withdrawn record. Now it is
                # active under this transaction's lock. Use the normal writer
                # so the new report replaces stale denial and origin fields
                # without resetting the confidence tally or attached evidence.
                restored = self.hcg.add_edge(
                    claim.source,
                    claim.target,
                    claim.relation,
                    properties=properties,
                    bidirectional=bidirectional,
                )
                if restored != current["id"]:
                    raise StaleRelationship("The restored edge changed identity")
            return Outcome(current["id"], True, replace["target"] if replace else None)

        return self.hcg.write_transaction(write)

    def history(self, edge: str) -> list[Change]:
        rows = self.hcg._execute_read(
            """
            MATCH (c:SophiaRelationshipChange {edge:$edge})
            RETURN c.payload AS payload ORDER BY c.occurred_at, c.event_id
            """,
            {"edge": edge},
        )
        return [Change.load(r["payload"]) for r in rows]

    def pending(
        self, life_id: str, limit: int = 64, *, after: Change | None = None
    ) -> list[Change]:
        rows = self.hcg._execute_read(
            """
            MATCH (c:SophiaRelationshipChange {life_id:$life, pending:true})
            WHERE $time IS NULL OR c.occurred_at > $time
               OR (c.occurred_at = $time AND c.event_id > $key)
            RETURN c.payload AS payload ORDER BY c.occurred_at, c.event_id LIMIT $limit
            """,
            {
                "life": life_id,
                "limit": limit,
                "time": after.occurred_at if after else None,
                "key": after.event_id if after else None,
            },
        )
        return [Change.load(r["payload"]) for r in rows]

    def acknowledge(self, life_id: str, events: list[str]) -> None:
        self.hcg._execute_query(
            """
            MATCH (c:SophiaRelationshipChange {life_id:$life, pending:true})
            WHERE c.event_id IN $events
            SET c.pending = false
            """,
            {"life": life_id, "events": events},
        )
