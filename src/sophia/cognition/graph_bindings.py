"""Life-scoped, exact correspondences between current HCG meaning and ordinary VSA states."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import hashlib
import logging
from typing import Any, Protocol

from neo4j import ManagedTransaction
from pydantic import BaseModel, ConfigDict, Field
import torch

from sophia.cognition.experience import (
    WIDTH,
    VECTOR_BYTES,
    canonical_json,
    vector_bytes,
    vector_rows,
)
from sophia.cognition.experience_content import content_cue
from sophia.cognition.tensors import content_digest
from sophia.hcg_client import HCGClient

logger = logging.getLogger(__name__)

GRAPH_BINDING_REPRESENTATION = "hcg-name-type-utf8-v2"
GRAPH_BINDING_PROPERTY = "cliste_bindings"


class GraphBindingIntegrityError(RuntimeError):
    """A historical binding is absent or its exact stored evidence is invalid."""


class GraphBindingRef(BaseModel):
    """Serializable reference to one immutable binding in the registry's life."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    binding_id: str = Field(min_length=1)
    node_uuid: str = Field(min_length=1)
    name: str = Field(min_length=1)
    node_type: str = Field(min_length=1)
    meaning_digest: str = Field(min_length=1)
    representation: str = Field(min_length=1)
    vector_digest: str = Field(min_length=1)
    established_event_id: str = Field(min_length=1)


@dataclass(frozen=True)
class GraphBinding:
    reference: GraphBindingRef
    cue: torch.Tensor

    def __post_init__(self) -> None:
        if (
            self.cue.shape != (WIDTH,)
            or self.cue.dtype != torch.complex64
            or not torch.isfinite(self.cue).all()
        ):
            raise ValueError(
                f"graph binding requires one finite complex64 vector of width {WIDTH}"
            )


class GraphBindingRegistry(Protocol):
    def establish(
        self, node_uuid: str, mention_name: str, event_id: str
    ) -> GraphBinding | None: ...
    def resolve(self, reference: GraphBindingRef) -> GraphBinding | None: ...
    def verify_current(self, reference: GraphBindingRef) -> GraphBinding | None: ...
    def read(self, reference: GraphBindingRef) -> GraphBinding: ...


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _meaning_digest(name: str, node_type: str) -> str:
    return _sha(canonical_json({"name": name, "node_type": node_type}).encode("utf-8"))


def _binding_id(
    life_id: str, node_uuid: str, meaning_digest: str, representation: str
) -> str:
    return _sha(
        canonical_json(
            {
                "life_id": life_id,
                "node_uuid": node_uuid,
                "meaning_digest": meaning_digest,
                "representation": representation,
            }
        ).encode("utf-8")
    )


def _meaning_cue(name: str, node_type: str) -> torch.Tensor:
    """Only resolved content crosses the encoding boundary."""
    return content_cue({"name": name, "type": node_type}, WIDTH)


def _node_meaning(node: Mapping[str, Any], node_uuid: str) -> tuple[str, str] | None:
    if node.get("uuid") != node_uuid:
        return None
    name, node_type = node.get("name"), node.get("type")
    if not isinstance(name, str) or not isinstance(node_type, str):
        return None
    if not name.strip() or not node_type.strip() or name.strip() == node_uuid:
        return None
    return name.strip(), node_type.strip()


def resolved_cue(
    node: Mapping[str, Any], node_uuid: str
) -> tuple[str, str, torch.Tensor] | None:
    """Resolve graph content for recall without establishing a new binding."""
    meaning = _node_meaning(node, node_uuid)
    if meaning is None:
        return None
    return *meaning, _meaning_cue(*meaning)


def _references(node: Mapping[str, Any]) -> dict[str, Any] | None:
    properties = node.get("properties", {})
    if not isinstance(properties, dict):
        return None
    references = properties.get(GRAPH_BINDING_PROPERTY, {})
    if not isinstance(references, dict):
        return None
    return dict(references)


def _decode_record(record: Mapping[str, Any]) -> GraphBinding:
    try:
        reference = GraphBindingRef.model_validate_json(record["reference_json"])
        payload = record["cue"]
        if (
            not isinstance(payload, (bytes, bytearray))
            or len(payload) != VECTOR_BYTES
            or record.get("cue_checksum") != _sha(bytes(payload))
            or record.get("reference_checksum")
            != _sha(record["reference_json"].encode("utf-8"))
            or reference.name != reference.name.strip()
            or reference.node_type != reference.node_type.strip()
            or reference.meaning_digest
            != _meaning_digest(reference.name, reference.node_type)
            or reference.binding_id
            != _binding_id(
                record["life_id"],
                reference.node_uuid,
                reference.meaning_digest,
                reference.representation,
            )
            or any(
                record.get(key) != getattr(reference, key)
                for key in (
                    "binding_id",
                    "node_uuid",
                    "meaning_digest",
                    "representation",
                    "vector_digest",
                )
            )
        ):
            raise GraphBindingIntegrityError(
                "invalid graph binding manifest or checksum"
            )
        cue = vector_rows(bytes(payload))[0]
        if content_digest(cue) != reference.vector_digest:
            raise GraphBindingIntegrityError("graph binding vector digest mismatch")
        return GraphBinding(reference, cue)
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise GraphBindingIntegrityError("invalid graph binding record") from error


class Neo4jGraphBindingRegistry:
    """Preserve exact graph cues and publish only a verified current reference.

    The active HCG reference is one map entry per continuing life. Old records
    remain readable even after a meaning changes or the graph node disappears.
    A changed name/type observed by this registry invalidates its pointer. An
    unobserved change followed by exact reversion cannot be distinguished by
    the initial fingerprint policy from unchanged meaning.

    Production supplies the continuing owner's fenced transaction runner.
    A standalone runner is available for isolated storage tests.
    """

    def __init__(
        self,
        hcg_client: HCGClient,
        life_id: str,
        *,
        owned_transaction: (
            Callable[
                [Callable[[ManagedTransaction], GraphBinding | None]],
                GraphBinding | None,
            ]
            | None
        ) = None,
    ) -> None:
        if not isinstance(life_id, str) or not life_id.strip():
            raise ValueError("graph binding registry requires a life ID")
        self._hcg = hcg_client
        self._life_id = life_id
        self._owned_transaction = owned_transaction
        self._schema_ready = False

    def _schema(self) -> None:
        if self._schema_ready:
            return
        with self._hcg.driver.session(database=self._hcg.database) as session:
            for statement in (
                "CREATE CONSTRAINT sophia_graph_binding_id IF NOT EXISTS "
                "FOR (b:SophiaGraphBinding) REQUIRE (b.life_id,b.binding_id) IS UNIQUE",
                # Older stores treated the content cue as a node identity. Keep
                # all records and the binding ID constraint when upgrading.
                "DROP CONSTRAINT sophia_graph_binding_vector IF EXISTS",
                "CREATE INDEX sophia_graph_binding_cue IF NOT EXISTS "
                "FOR (b:SophiaGraphBinding) ON (b.life_id,b.vector_digest)",
            ):
                session.run(statement).consume()
        self._schema_ready = True

    def _run(
        self, operation: Callable[[ManagedTransaction], GraphBinding | None]
    ) -> GraphBinding | None:
        self._schema()
        if self._owned_transaction is not None:
            return self._owned_transaction(operation)
        with self._hcg.driver.session(database=self._hcg.database) as session:
            return session.execute_write(operation)

    def _record(self, tx: ManagedTransaction, binding_id: str) -> dict[str, Any] | None:
        result = tx.run(
            "MATCH (b:SophiaGraphBinding {life_id:$life,binding_id:$binding}) RETURN properties(b) AS record",
            life=self._life_id,
            binding=binding_id,
        ).single()
        return dict(result["record"]) if result is not None else None

    def _stored(
        self, tx: ManagedTransaction, reference: GraphBindingRef
    ) -> GraphBinding:
        record = self._record(tx, reference.binding_id)
        if record is None:
            raise GraphBindingIntegrityError("historical graph binding is missing")
        binding = _decode_record(record)
        if binding.reference != reference:
            raise GraphBindingIntegrityError(
                "graph binding reference disagrees with stored identity"
            )
        return binding

    def _new_binding(
        self,
        tx: ManagedTransaction,
        node_uuid: str,
        name: str,
        node_type: str,
        event_id: str,
        meaning_digest: str,
        binding_id: str,
    ) -> GraphBinding | None:
        cue = _meaning_cue(name, node_type)
        raw = vector_bytes(cue[None])
        digest = content_digest(cue)
        match = tx.run(
            "MATCH (b:SophiaGraphBinding {life_id:$life,vector_digest:$digest}) "
            "WHERE b.meaning_digest IS NULL OR b.meaning_digest <> $meaning "
            "RETURN b.binding_id AS binding_id LIMIT 1",
            life=self._life_id,
            digest=digest,
            meaning=meaning_digest,
        ).single()
        if match is not None:
            logger.warning("Graph cue collision; no additional binding established")
            return None
        reference = GraphBindingRef(
            binding_id=binding_id,
            node_uuid=node_uuid,
            name=name,
            node_type=node_type,
            meaning_digest=meaning_digest,
            representation=GRAPH_BINDING_REPRESENTATION,
            vector_digest=digest,
            established_event_id=event_id,
        )
        reference_json = canonical_json(reference.model_dump(mode="json"))
        tx.run(
            "CREATE (:SophiaGraphBinding {life_id:$life,binding_id:$id,node_uuid:$uuid,"
            "meaning_digest:$meaning,representation:$representation,vector_digest:$digest,"
            "reference_json:$reference,reference_checksum:$reference_checksum,cue:$cue,cue_checksum:$checksum})",
            life=self._life_id,
            id=binding_id,
            uuid=node_uuid,
            meaning=meaning_digest,
            representation=reference.representation,
            digest=digest,
            reference=reference_json,
            reference_checksum=_sha(reference_json.encode("utf-8")),
            cue=bytearray(raw),
            checksum=_sha(raw),
        ).consume()
        return self._stored(tx, reference)

    def establish(
        self, node_uuid: str, mention_name: str, event_id: str
    ) -> GraphBinding | None:
        if (
            not node_uuid
            or not isinstance(mention_name, str)
            or not mention_name.strip()
        ):
            return None
        if not isinstance(event_id, str) or not event_id.strip():
            raise ValueError("graph binding requires an establishing experience ID")

        def operation(tx: ManagedTransaction) -> GraphBinding | None:
            with self._hcg.in_transaction(tx):
                node = self._hcg.lock_content_node(node_uuid)
                if node is None:
                    return None
                meaning = _node_meaning(node, node_uuid)
                if meaning is None or mention_name.strip() != meaning[0]:
                    return None
                references = _references(node)
                if references is None:
                    logger.warning(
                        "Invalid HCG binding reference map; no binding established"
                    )
                    return None
                name, node_type = meaning
                meaning_digest = _meaning_digest(name, node_type)
                binding_id = _binding_id(
                    self._life_id,
                    node_uuid,
                    meaning_digest,
                    GRAPH_BINDING_REPRESENTATION,
                )
                record = self._record(tx, binding_id)
                if record is None:
                    binding = self._new_binding(
                        tx,
                        node_uuid,
                        name,
                        node_type,
                        event_id,
                        meaning_digest,
                        binding_id,
                    )
                    if binding is None:
                        return None
                else:
                    try:
                        binding = _decode_record(record)
                    except GraphBindingIntegrityError:
                        logger.warning(
                            "Invalid existing graph binding; no cue established"
                        )
                        return None
                    if (
                        binding.reference.binding_id != binding_id
                        or binding.reference.node_uuid != node_uuid
                        or binding.reference.name != name
                        or binding.reference.node_type != node_type
                        or binding.reference.meaning_digest != meaning_digest
                        or binding.reference.representation
                        != GRAPH_BINDING_REPRESENTATION
                    ):
                        return None
                value = binding.reference.model_dump(mode="json")
                if references.get(self._life_id) != value:
                    references[self._life_id] = value
                    self._hcg.update_node(
                        node_uuid, {GRAPH_BINDING_PROPERTY: references}
                    )
                return binding

        return self._run(operation)

    def _current(
        self,
        tx: ManagedTransaction,
        reference: GraphBindingRef,
        *,
        invalidate_stale: bool,
    ) -> GraphBinding | None:
        if reference.representation != GRAPH_BINDING_REPRESENTATION:
            return None
        with self._hcg.in_transaction(tx):
            node = (
                self._hcg.lock_content_node(reference.node_uuid)
                if invalidate_stale
                else self._hcg.get_node(reference.node_uuid)
            )
            if node is None:
                return None
            references = _references(node)
            if references is None or references.get(
                self._life_id
            ) != reference.model_dump(mode="json"):
                return None
            meaning = _node_meaning(node, reference.node_uuid)
            if (
                meaning is None
                or meaning != (reference.name, reference.node_type)
                or _meaning_digest(*meaning) != reference.meaning_digest
            ):
                if invalidate_stale:
                    # Only invalidate this life's observed stale pointer. The
                    # prior record and references belonging to other lives stay.
                    del references[self._life_id]
                    self._hcg.update_node(
                        reference.node_uuid, {GRAPH_BINDING_PROPERTY: references}
                    )
                return None
            try:
                return self._stored(tx, reference)
            except GraphBindingIntegrityError:
                logger.warning("Invalid current graph binding; no cue resolved")
                return None

    def resolve(self, reference: GraphBindingRef) -> GraphBinding | None:
        return self._run(lambda tx: self._current(tx, reference, invalidate_stale=True))

    def verify_current(self, reference: GraphBindingRef) -> GraphBinding | None:
        """Verify current meaning and retained cue without graph mutation."""
        with self._hcg.driver.session(database=self._hcg.database) as session:
            return session.execute_read(
                lambda tx: self._current(tx, reference, invalidate_stale=False)
            )

    def read(self, reference: GraphBindingRef) -> GraphBinding:
        """Read historical exact vector evidence independently of the live graph."""
        binding = self._run(lambda tx: self._stored(tx, reference))
        if binding is None:
            raise GraphBindingIntegrityError("historical graph binding is missing")
        return binding
