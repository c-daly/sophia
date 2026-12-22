"""Durable proposal resolutions and effect receipts, separate from semantic HCG nodes."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from typing import Any, Protocol

from neo4j import Driver, ManagedTransaction


class ProposalProcessingError(RuntimeError):
    """A durable processing operation could not be established."""


class ProposalProcessingConflict(ProposalProcessingError):
    """The logical proposal identity has already been used for different input."""


@dataclass(frozen=True)
class ProcessingState:
    steps: dict[str, dict[str, Any]]
    result: dict[str, Any] | None


class ProposalProcessingStore(Protocol):
    """Store one immutable input identity and its ordered effects per life."""

    @property
    def life_id(self) -> str: ...

    def begin(
        self, processing_id: str, proposal: dict[str, Any]
    ) -> ProcessingState: ...
    def remember(
        self, processing_id: str, step: str, value: dict[str, Any]
    ) -> dict[str, Any]: ...
    def complete(
        self, processing_id: str, result: dict[str, Any]
    ) -> dict[str, Any]: ...


def _json(value: dict[str, Any]) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _decode(value: Any, digest: Any) -> dict[str, Any]:
    if not isinstance(value, str) or _digest(value) != digest:
        raise ProposalProcessingError("corrupt proposal processing record")
    try:
        decoded = json.loads(value)
    except ValueError as error:
        raise ProposalProcessingError("invalid proposal processing record") from error
    if not isinstance(decoded, dict):
        raise ProposalProcessingError("invalid proposal processing record")
    return decoded


class Neo4jProposalProcessingStore:
    """Journal for effect intents, resolutions and completion of one Sophia life.

    Each decision/receipt is committed separately around its external effect.
    The owner reuses the committed decision if the effect or its receipt failed.
    Lock the proposal record before updating steps or completing, retaining the
    first persisted resolution if an identical delivery retries concurrently.
    """

    def __init__(self, driver: Driver, life_id: str, database: str = "neo4j") -> None:
        if not life_id:
            raise ValueError("proposal processing requires a life ID")
        self._driver = driver
        self._life_id = life_id
        self._database = database
        self._schema_ready = False

    @property
    def life_id(self) -> str:
        return self._life_id

    def _schema(self) -> None:
        if self._schema_ready:
            return
        with self._driver.session(database=self._database) as session:
            for statement in (
                "CREATE CONSTRAINT sophia_proposal_identity IF NOT EXISTS "
                "FOR (p:SophiaProposalProcessing) REQUIRE (p.life_id, p.processing_id) IS UNIQUE",
                "CREATE CONSTRAINT sophia_proposal_step IF NOT EXISTS "
                "FOR (s:SophiaProposalStep) REQUIRE (s.life_id, s.processing_id, s.step) IS UNIQUE",
            ):
                session.run(statement).consume()
        self._schema_ready = True

    def _lock(self, tx: ManagedTransaction, processing_id: str) -> dict[str, Any]:
        result = tx.run(
            "MATCH (p:SophiaProposalProcessing {life_id:$life,processing_id:$id}) "
            "SET p.lock=coalesce(p.lock,0)+1 RETURN properties(p) AS record",
            life=self._life_id,
            id=processing_id,
        ).single()
        if result is None:
            raise ProposalProcessingError("proposal processing has not begun")
        return dict(result["record"])

    @staticmethod
    def _result(record: dict[str, Any]) -> dict[str, Any] | None:
        if "result" not in record and "result_digest" not in record:
            return None
        return _decode(record.get("result"), record.get("result_digest"))

    def begin(self, processing_id: str, proposal: dict[str, Any]) -> ProcessingState:
        if not isinstance(processing_id, str) or not processing_id:
            raise ValueError("proposal processing requires a logical ID")
        input_digest = _digest(_json(proposal))
        self._schema()

        def run(tx: ManagedTransaction) -> ProcessingState:
            tx.run(
                "MERGE (p:SophiaProposalProcessing {life_id:$life,processing_id:$id}) "
                "ON CREATE SET p.input_digest=$digest, p.lock=0",
                life=self._life_id,
                id=processing_id,
                digest=input_digest,
            ).consume()
            record = self._lock(tx, processing_id)
            if record.get("input_digest") != input_digest:
                raise ProposalProcessingConflict(
                    "conflicting input for proposal processing identity"
                )
            result = self._result(record)
            steps = {
                row["step"]: _decode(row["value"], row["digest"])
                for row in tx.run(
                    "MATCH (s:SophiaProposalStep {life_id:$life,processing_id:$id}) "
                    "RETURN s.step AS step,s.value AS value,s.digest AS digest",
                    life=self._life_id,
                    id=processing_id,
                )
            }
            return ProcessingState(steps, result)

        with self._driver.session(database=self._database) as session:
            return session.execute_write(run)

    def remember(
        self, processing_id: str, step: str, value: dict[str, Any]
    ) -> dict[str, Any]:
        text = _json(value)

        def run(tx: ManagedTransaction) -> dict[str, Any]:
            record = self._lock(tx, processing_id)
            existing = tx.run(
                "MATCH (s:SophiaProposalStep {life_id:$life,processing_id:$id,step:$step}) "
                "RETURN s.value AS value,s.digest AS digest",
                life=self._life_id,
                id=processing_id,
                step=step,
            ).single()
            if existing is not None:
                return _decode(existing["value"], existing["digest"])
            if self._result(record) is not None:
                raise ProposalProcessingError(
                    "cannot add a step to completed proposal processing"
                )
            tx.run(
                "CREATE (:SophiaProposalStep {life_id:$life,processing_id:$id,step:$step,"
                "value:$value,digest:$digest})",
                life=self._life_id,
                id=processing_id,
                step=step,
                value=text,
                digest=_digest(text),
            ).consume()
            return _decode(text, _digest(text))

        with self._driver.session(database=self._database) as session:
            return session.execute_write(run)

    def complete(self, processing_id: str, result: dict[str, Any]) -> dict[str, Any]:
        completed = {
            **result,
            "processing_completed_at": datetime.now(timezone.utc).isoformat(),
        }
        text = _json(completed)

        def run(tx: ManagedTransaction) -> dict[str, Any]:
            record = self._lock(tx, processing_id)
            existing = self._result(record)
            if existing is not None:
                prior_result = {
                    key: value
                    for key, value in existing.items()
                    if key != "processing_completed_at"
                }
                if _json(prior_result) != _json(result):
                    raise ProposalProcessingError("completed proposal result changed")
                return existing
            tx.run(
                "MATCH (p:SophiaProposalProcessing {life_id:$life,processing_id:$id}) "
                "SET p.result=$result, p.result_digest=$digest",
                life=self._life_id,
                id=processing_id,
                result=text,
                digest=_digest(text),
            ).consume()
            return _decode(text, _digest(text))

        with self._driver.session(database=self._database) as session:
            return session.execute_write(run)
