"""Durable proposals for graph maintenance, separate from active HCG facts."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
import json
from typing import Any
from uuid import uuid4

from neo4j import ManagedTransaction

from sophia.hcg_client.client import HCGClient
from sophia.hcg_client.relationships import Relationship
from sophia.ingestion.proposal_processing_store import OwnedTransaction


@dataclass(frozen=True)
class Report:
    key: str
    life_id: str
    proposal_id: str
    claim: Relationship
    conversation: str
    supports: bool
    properties: dict[str, Any]
    credited: str | None
    withdrawn_revision: str | None


class ReportStore:
    """One report per directed claim and original proposal, fenced by its receipt."""

    def __init__(self, hcg: HCGClient):
        self.hcg = hcg

    def stage(
        self,
        claim: Relationship,
        *,
        supports: bool,
        credited: str | None,
        conversation: str,
        properties: dict[str, Any],
    ) -> None:
        """Called inside the proposal's exactly-once confidence step."""
        self.hcg._execute_query(
            """
            OPTIONAL MATCH (e:Node:WithdrawnRelationship
                {source:$source, relation:$relation, target:$target})
            CREATE (:SophiaRelationshipReport {
                key:$key, life_id:$life, processing_id:$proposal, pending:true,
                created_at:datetime.realtime(), source:$source, relation:$relation,
                target:$target, conversation:$conversation, supports:$supports,
                credited:$credited, step:$step, withdrawn_revision:e.__sophia_revision,
                material:$material
            })
            """,
            {
                **asdict(claim),
                "key": str(uuid4()),
                "life": properties["proposal_processing_life_id"],
                "proposal": properties["proposal_processing_id"],
                "conversation": conversation,
                "supports": supports,
                "credited": credited,
                "step": properties["proposal_processing_step"],
                "material": json.dumps(properties, allow_nan=False, sort_keys=True),
            },
        )

    def pending(
        self, life_id: str, nodes: list[str] | None = None, *, limit: int = 128
    ) -> list[Report]:
        """A denial alone stays available until there is a claim to challenge."""
        rows = self.hcg._execute_read(
            """
            MATCH (r:SophiaRelationshipReport {life_id:$life, pending:true})
            WHERE ($nodes IS NULL OR r.source IN $nodes OR r.target IN $nodes)
            AND EXISTS {
                MATCH (p:SophiaProposalProcessing {life_id:$life, processing_id:r.processing_id})
                WHERE p.result IS NOT NULL
            }
            AND (r.supports OR r.credited IS NOT NULL OR EXISTS {
                MATCH (:Node&!WithdrawnRelationship {source:r.source,relation:r.relation,target:r.target})
            })
            RETURN properties(r) AS report ORDER BY r.created_at, r.key LIMIT $limit
            """,
            {"life": life_id, "nodes": nodes, "limit": limit},
        )
        return [
            Report(
                r["key"],
                r["life_id"],
                r["processing_id"],
                Relationship.of(r),
                r["conversation"],
                r["supports"],
                json.loads(r["material"]),
                r.get("credited"),
                r.get("withdrawn_revision"),
            )
            for row in rows
            for r in (row["report"],)
        ]

    def finish(
        self,
        report: Report,
        operation: Callable[[], tuple[str, str | None]],
        *,
        owned_transaction: OwnedTransaction,
    ) -> bool:
        """Commit a disposition, optional edit and any first vote together."""
        params = {"life": report.life_id, "key": report.key}

        def write() -> bool:
            rows = self.hcg._execute_read(
                """
                MATCH (r:SophiaRelationshipReport {life_id:$life,key:$key})
                SET r.__lock=true REMOVE r.__lock
                RETURN r.pending AS pending
                """,
                params,
            )
            if len(rows) != 1 or not rows[0]["pending"]:
                return False
            disposition, edge = operation()
            self.hcg._execute_query(
                """
                MATCH (r:SophiaRelationshipReport {life_id:$life,key:$key})
                SET r.pending=false, r.disposition=$disposition, r.edge=$edge
                """,
                {**params, "edge": edge, "disposition": disposition},
            )
            return edge is not None

        def commit(tx: ManagedTransaction) -> bool:
            with self.hcg.in_transaction(tx):
                return write()

        return owned_transaction(commit)
