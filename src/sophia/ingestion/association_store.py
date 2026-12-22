"""Durable replay of Sophia's single associative enrichment decision."""

from __future__ import annotations

from typing import Any, Protocol

from neo4j import Driver, ManagedTransaction
from pydantic import AwareDatetime, BaseModel, ConfigDict

from sophia.cognition.associative_enrichment import AssociationResult, GraphAnnotation
from sophia.cognition.experience import canonical_json
from sophia.cognition.experience_store import chunk_manifest, read_chunks, write_chunks
from sophia.ingestion.proposal_processing_store import OwnedTransaction


class AssociationDeliveryPlan(BaseModel):
    """The original decision, retained before committing its experience events."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    input_digest: str
    prepared_at: AwareDatetime
    annotation: GraphAnnotation
    result: AssociationResult


class AssociationStoreError(RuntimeError):
    """An associative delivery's original decision could not be established."""


class AssociationPlanStore(Protocol):
    def load(self, proposal_id: str) -> AssociationDeliveryPlan | None: ...

    def save(
        self, proposal_id: str, plan: AssociationDeliveryPlan
    ) -> AssociationDeliveryPlan: ...

    def has_committed_annotation(self, annotation_id: str) -> bool: ...


class Neo4jAssociationPlanStore:
    """Keep replay decisions scoped to a life and its existing writer fence."""

    def __init__(
        self,
        driver: Driver,
        life_id: str,
        database: str,
        *,
        owned_transaction: OwnedTransaction,
    ) -> None:
        self._driver = driver
        self._life_id = life_id
        self._database = database
        self._run = owned_transaction
        self._schema_ready = False

    def _schema(self) -> None:
        if not self._schema_ready:
            with self._driver.session(database=self._database) as session:
                session.run(
                    "CREATE CONSTRAINT sophia_association_delivery_identity IF NOT EXISTS "
                    "FOR (p:SophiaAssociationDelivery) "
                    "REQUIRE (p.life_id,p.proposal_id) IS UNIQUE"
                ).consume()
            self._schema_ready = True

    def _decode(
        self, tx: ManagedTransaction, proposal_id: str, manifest: dict[str, Any]
    ) -> AssociationDeliveryPlan:
        payload = read_chunks(
            tx, self._life_id, f"association:{proposal_id}", "payload", manifest
        )
        plan = AssociationDeliveryPlan.model_validate_json(payload)
        if plan.annotation.proposal_event_id != proposal_id:
            raise AssociationStoreError("associative delivery identity changed")
        return plan

    def load(self, proposal_id: str) -> AssociationDeliveryPlan | None:
        self._schema()

        def read(tx: ManagedTransaction) -> AssociationDeliveryPlan | None:
            record = tx.run(
                "MATCH (p:SophiaAssociationDelivery {life_id:$life,proposal_id:$id}) "
                "RETURN properties(p) AS manifest",
                life=self._life_id,
                id=proposal_id,
            ).single()
            if record is None:
                return None
            return self._decode(tx, proposal_id, record["manifest"])

        return self._run(read)

    def save(
        self, proposal_id: str, plan: AssociationDeliveryPlan
    ) -> AssociationDeliveryPlan:
        if plan.annotation.proposal_event_id != proposal_id:
            raise AssociationStoreError("associative delivery identity changed")
        self._schema()
        payload = canonical_json(plan.model_dump(mode="json")).encode()
        manifest = chunk_manifest(payload, "payload")

        def write(tx: ManagedTransaction) -> AssociationDeliveryPlan:
            record = tx.run(
                "MATCH (p:SophiaAssociationDelivery {life_id:$life,proposal_id:$id}) "
                "RETURN properties(p) AS manifest",
                life=self._life_id,
                id=proposal_id,
            ).single()
            if record is not None:
                prior = self._decode(tx, proposal_id, record["manifest"])
                if record["manifest"]["payload_digest"] != manifest["payload_digest"]:
                    raise AssociationStoreError(
                        "associative delivery decision already committed"
                    )
                return prior
            tx.run(
                "CREATE (p:SophiaAssociationDelivery {life_id:$life,proposal_id:$id}) "
                "SET p += $manifest",
                life=self._life_id,
                id=proposal_id,
                manifest=manifest,
            ).consume()
            write_chunks(
                tx, self._life_id, f"association:{proposal_id}", "payload", payload
            )
            return plan

        return self._run(write)

    def has_committed_annotation(self, annotation_id: str) -> bool:
        """Recognize previously completed, pre-enrichment graph annotations."""

        def read(tx: ManagedTransaction) -> bool:
            record = tx.run(
                "MATCH (j:SophiaExperienceJournal {life_id:$life,event_id:$id}) "
                "RETURN j.receipt_digest IS NOT NULL AS committed",
                life=self._life_id,
                id=annotation_id,
            ).single()
            return record is not None and bool(record["committed"])

        return self._run(read)
