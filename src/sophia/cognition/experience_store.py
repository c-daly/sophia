"""Durable experience admission and checkpoint storage outside the HCG ontology."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
import hashlib
import logging
from typing import Any, Literal, Protocol, TypeVar, cast
from uuid import uuid4

from neo4j import Driver, ManagedTransaction

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class JournalEntry:
    sequence: int
    event_id: str
    payload: bytes
    receipt: bytes | None


@dataclass(frozen=True)
class JournalMetadata:
    """Small, immutable index of the actual admitted experience for inspection."""

    conversation_id: str
    request_id: str
    experience_kind: str
    source: str
    role: str
    occurred_at: str
    produced_at: str | None
    related_event_ids: tuple[str, ...]
    association_status: str | None = None
    graph_stored_node_count: int | None = None
    graph_stored_edge_count: int | None = None

    def properties(self) -> dict[str, Any]:
        return {
            "conversation_id": self.conversation_id,
            "request_id": self.request_id,
            "experience_kind": self.experience_kind,
            "source": self.source,
            "role": self.role,
            "occurred_at": self.occurred_at,
            "produced_at": self.produced_at,
            "related_event_ids": list(self.related_event_ids),
            "association_status": self.association_status,
            "graph_stored_node_count": self.graph_stored_node_count,
            "graph_stored_edge_count": self.graph_stored_edge_count,
        }


@dataclass(frozen=True)
class JournalReadRecord:
    """Read-only journal metadata and the verified receipt, if completed."""

    sequence: int
    event_id: str
    properties: Mapping[str, Any]
    receipt: bytes | None
    payload: bytes | None = None


@dataclass(frozen=True)
class JournalReadPage:
    records: tuple[JournalReadRecord, ...]
    high_watermark: int
    next_sequence: int | None


@dataclass(frozen=True)
class JournalScopePage:
    scopes: tuple[tuple[str, int], ...]
    next_id: str | None
    has_unindexed_records: bool = False


@dataclass(frozen=True)
class JournalBrowseItem:
    """Aggregated admission metadata for one scope at a captured watermark."""

    identity: str
    life_id: str
    conversation_id: str | None
    summary: dict[str, Any]


@dataclass(frozen=True)
class JournalBrowsePage:
    items: tuple[JournalBrowseItem, ...]
    next_id: str | None
    next_sequence: int | None = None
    high_watermark: int | None = None
    completed_watermark: int | None = None
    has_unindexed_records: bool = False


@dataclass(frozen=True)
class Checkpoint:
    sequence: int
    payload: bytes


@dataclass(frozen=True)
class StoreState:
    checkpoint: Checkpoint | None
    entries: tuple[JournalEntry, ...]
    receipts: tuple[tuple[int, str, bytes], ...] = ()
    recovered: bool = False


class ExperienceStore(Protocol):
    """One durable journal per life, with a unique writer identity per owner."""

    lease_seconds: int

    def claim(self, life_id: str, writer_id: str) -> None: ...
    def renew(self, life_id: str, writer_id: str) -> None: ...
    def release(self, life_id: str, writer_id: str) -> None: ...
    def run_owned(
        self,
        life_id: str,
        writer_id: str,
        operation: Callable[[ManagedTransaction], _T],
    ) -> _T: ...
    def load(
        self,
        life_id: str,
        writer_id: str,
        *,
        previous: bool = False,
        genesis: bool = False,
    ) -> StoreState: ...
    def append(
        self,
        life_id: str,
        writer_id: str,
        event_id: str,
        payload: bytes,
        metadata: JournalMetadata | None = None,
    ) -> JournalEntry: ...
    def complete(
        self, life_id: str, writer_id: str, sequence: int, receipt: bytes
    ) -> None: ...
    def checkpoint(
        self, life_id: str, writer_id: str, checkpoint: Checkpoint
    ) -> None: ...


class ExperienceStoreError(RuntimeError):
    """Failure to establish a durable memory operation."""


class OwnershipError(ExperienceStoreError):
    """Another writer holds the life, or the caller's lease has expired."""


class JournalConflictError(ExperienceStoreError):
    """A conflicting event identity, receipt or admission sequence."""


class CorruptExperienceStore(ExperienceStoreError):
    """Stored records do not establish a verified continuing history."""


_T = TypeVar("_T")
_CHUNK_BYTES = 256 * 1024
_CHUNK_BATCH = 16
_BROWSE_CATEGORY_LIMIT = 32

# These are aggregate journal metadata values, never receipt/readback checks.
_BROWSE_AGGREGATES = """
count(j) AS occurrence_count,
sum(CASE WHEN j.sequence <= completed THEN 1 ELSE 0 END) AS completed_count,
min(j.sequence) AS first_sequence,
max(j.sequence) AS last_sequence,
toString(min(datetime(j.occurred_at))) AS first_occurred_at,
toString(max(datetime(j.occurred_at))) AS last_occurred_at,
count(DISTINCT j.conversation_id) AS conversation_count,
count(DISTINCT CASE WHEN j.conversation_id IS NOT NULL AND j.request_id IS NOT NULL
    THEN [j.conversation_id,j.request_id] END) AS request_count,
sum(CASE WHEN j.conversation_id IS NOT NULL AND j.request_id IS NOT NULL
    AND j.experience_kind IS NOT NULL AND j.source IS NOT NULL
    AND j.role IS NOT NULL AND j.occurred_at IS NOT NULL THEN 1 ELSE 0 END) AS indexed_count,
sum(CASE WHEN j.source='sophia' AND j.role='association_query' THEN 1 ELSE 0 END)
    AS association_query_count,
sum(CASE WHEN j.source='sophia' AND j.role='graph_annotation' THEN 1 ELSE 0 END)
    AS graph_annotation_count,
sum(CASE WHEN j.source='sophia' AND j.role='graph_annotation'
    AND j.graph_stored_node_count IS NOT NULL AND j.graph_stored_edge_count IS NOT NULL
    THEN 1 ELSE 0 END) AS graph_result_count,
sum(CASE WHEN j.source='sophia' AND j.role='graph_annotation'
    AND j.graph_stored_node_count IS NOT NULL AND j.graph_stored_edge_count IS NOT NULL
    THEN j.graph_stored_node_count ELSE 0 END) AS graph_stored_node_count,
sum(CASE WHEN j.source='sophia' AND j.role='graph_annotation'
    AND j.graph_stored_node_count IS NOT NULL AND j.graph_stored_edge_count IS NOT NULL
    THEN j.graph_stored_edge_count ELSE 0 END) AS graph_stored_edge_count
"""

_BROWSE_CATEGORY_AGGREGATES = """
UNWIND [
    {dimension:'role_counts', label:j.role},
    {dimension:'experience_kind_counts', label:j.experience_kind},
    {dimension:'source_counts', label:j.source},
    {dimension:'association_status_counts',
     label:CASE WHEN j.source='sophia' AND j.role='association_query' THEN j.association_status END}
] AS category
WITH identity, category.dimension AS dimension, category.label AS label
WHERE label IS NOT NULL
WITH identity, dimension, label, count(*) AS amount
ORDER BY identity, dimension, amount DESC, label
RETURN identity, dimension, collect({label:label, amount:amount})[..$category_limit] AS counts
"""

_CONSTRAINTS = (
    "CREATE CONSTRAINT sophia_memory_life IF NOT EXISTS "
    "FOR (n:SophiaMemoryLife) REQUIRE n.life_id IS UNIQUE",
    "CREATE CONSTRAINT sophia_experience_event IF NOT EXISTS "
    "FOR (n:SophiaExperienceJournal) REQUIRE (n.life_id, n.event_id) IS UNIQUE",
    "CREATE CONSTRAINT sophia_experience_sequence IF NOT EXISTS "
    "FOR (n:SophiaExperienceJournal) REQUIRE (n.life_id, n.sequence) IS UNIQUE",
    "CREATE CONSTRAINT sophia_memory_generation IF NOT EXISTS "
    "FOR (n:SophiaMemoryCheckpoint) REQUIRE (n.life_id, n.generation) IS UNIQUE",
    "CREATE CONSTRAINT sophia_memory_chunk IF NOT EXISTS "
    "FOR (n:SophiaMemoryChunk) "
    "REQUIRE (n.life_id, n.record_key, n.kind, n.position) IS UNIQUE",
    "CREATE INDEX sophia_experience_role_sequence IF NOT EXISTS "
    "FOR (n:SophiaExperienceJournal) ON (n.life_id, n.role, n.sequence)",
    "CREATE INDEX sophia_experience_conversation_sequence IF NOT EXISTS "
    "FOR (n:SophiaExperienceJournal) ON (n.life_id, n.conversation_id, n.sequence)",
)


def _validate_id(value: str, label: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"expected a nonempty {label}")


def _validate_bytes(payload: bytes) -> None:
    if not isinstance(payload, bytes):
        raise TypeError("experience store expects immutable bytes")


def chunk_manifest(payload: bytes, kind: str) -> dict[str, int | str]:
    """Describe an immutable payload for the shared life-scoped chunk store."""
    return {
        f"{kind}_size": len(payload),
        f"{kind}_digest": hashlib.sha256(payload).hexdigest(),
        f"{kind}_parts": (len(payload) + _CHUNK_BYTES - 1) // _CHUNK_BYTES,
    }


def _checked_manifest(record: Mapping[str, Any], kind: str) -> tuple[int, str, int]:
    size = record.get(f"{kind}_size")
    digest = record.get(f"{kind}_digest")
    count = record.get(f"{kind}_parts")
    if (
        type(size) is not int
        or size < 0
        or not isinstance(digest, str)
        or len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
        or type(count) is not int
        or count != (size + _CHUNK_BYTES - 1) // _CHUNK_BYTES
    ):
        raise CorruptExperienceStore(f"invalid {kind} manifest")
    return size, digest, count


def write_chunks(
    tx: ManagedTransaction, life_id: str, record_key: str, kind: str, payload: bytes
) -> None:
    """Limit every Bolt write to a fixed number of bounded binary chunks."""
    batch_bytes = _CHUNK_BYTES * _CHUNK_BATCH
    for start in range(0, len(payload), batch_bytes):
        parts = [
            {
                "position": offset // _CHUNK_BYTES,
                "data": bytearray(payload[offset : offset + _CHUNK_BYTES]),
            }
            for offset in range(
                start, min(len(payload), start + batch_bytes), _CHUNK_BYTES
            )
        ]
        tx.run(
            "UNWIND $parts AS part "
            "CREATE (:SophiaMemoryChunk {life_id:$life_id, record_key:$record_key, "
            "kind:$kind, position:part.position, data:part.data})",
            life_id=life_id,
            record_key=record_key,
            kind=kind,
            parts=parts,
        ).consume()


def _verified_chunks(
    tx: ManagedTransaction,
    life_id: str,
    record_key: str,
    kind: str,
    manifest: Mapping[str, Any],
) -> Iterator[bytes | bytearray]:
    size, digest, count = _checked_manifest(manifest, kind)
    result = tx.run(
        "MATCH (c:SophiaMemoryChunk {life_id:$life_id, record_key:$record_key, kind:$kind}) "
        "RETURN c.position AS position, c.data AS data ORDER BY c.position",
        life_id=life_id,
        record_key=record_key,
        kind=kind,
    )
    checksum = hashlib.sha256()
    length = 0
    observed = 0
    for chunk in result:
        data = chunk["data"]
        if (
            chunk["position"] != observed
            or observed >= count
            or not isinstance(data, (bytes, bytearray))
            or len(data) != min(_CHUNK_BYTES, size - length)
        ):
            raise CorruptExperienceStore(f"invalid {kind} chunks")
        checksum.update(data)
        length += len(data)
        observed += 1
        yield data
    if observed != count or length != size or checksum.hexdigest() != digest:
        raise CorruptExperienceStore(f"{kind} checksum or chunk count mismatch")


def read_chunks(
    tx: ManagedTransaction,
    life_id: str,
    record_key: str,
    kind: str,
    manifest: Mapping[str, Any],
) -> bytes:
    """Read and verify a life-scoped chunked payload in order."""
    payload = bytearray()
    for data in _verified_chunks(tx, life_id, record_key, kind, manifest):
        payload.extend(data)
    return bytes(payload)


def _journal_key(sequence: int) -> str:
    return f"journal:{sequence}"


def _checkpoint_key(generation: str) -> str:
    return f"checkpoint:{generation}"


class Neo4jExperienceStore:
    """Neo4j-authoritative memory, using the application's existing borrowed driver.

    A writer ID is a fresh token for one owner lifetime. Each operation first
    takes a write lock on the life and checks the lease against the database's
    realtime clock. The lock is held through all record writes and the final
    renewal so even an expired long operation cannot overlap a takeover.
    """

    def __init__(
        self, driver: Driver, database: str = "neo4j", lease_seconds: int = 120
    ) -> None:
        if type(lease_seconds) is not int or lease_seconds < 1:
            raise ValueError("lease_seconds must be a positive integer")
        self._driver = driver
        self._database = database
        self.lease_seconds = lease_seconds
        self._schema_ready = False
        self._claims: dict[tuple[str, str], int] = {}

    def _schema(self) -> None:
        if self._schema_ready:
            return
        with self._driver.session(database=self._database) as session:
            for statement in _CONSTRAINTS:
                session.run(statement).consume()
        self._schema_ready = True

    @staticmethod
    def _lock_life(
        tx: ManagedTransaction, life_id: str, *, create: bool = False
    ) -> dict[str, Any] | None:
        match = (
            "MERGE (l:SophiaMemoryLife {life_id:$life_id}) "
            "ON CREATE SET l.admitted_sequence=0, l.completed_sequence=0, l.fence=0, l.lock=0 "
            if create
            else "MATCH (l:SophiaMemoryLife {life_id:$life_id}) "
        )
        # The dependent property update acquires a Neo4j node write lock before
        # reading ownership. It remains held until this managed transaction ends.
        record = tx.run(
            match + "SET l.lock=coalesce(l.lock,0)+1 RETURN properties(l) AS state",
            life_id=life_id,
        ).single()
        return cast(dict[str, Any], record["state"]) if record is not None else None

    @staticmethod
    def _now(tx: ManagedTransaction) -> int:
        record = tx.run("RETURN datetime.realtime().epochMillis AS now").single(
            strict=True
        )
        return cast(int, record["now"])

    @staticmethod
    def _watermarks(state: Mapping[str, Any]) -> tuple[int, int]:
        admitted = state.get("admitted_sequence")
        completed = state.get("completed_sequence")
        if (
            type(admitted) is not int
            or type(completed) is not int
            or not 0 <= completed <= admitted <= completed + 1
        ):
            raise CorruptExperienceStore("inconsistent admission sequence watermarks")
        return admitted, completed

    def _renew_locked(self, tx: ManagedTransaction, life_id: str) -> None:
        tx.run(
            "MATCH (l:SophiaMemoryLife {life_id:$life_id}) SET l.lease_until=$until",
            life_id=life_id,
            until=self._now(tx) + self.lease_seconds * 1000,
        ).consume()

    def claim(self, life_id: str, writer_id: str) -> None:
        _validate_id(life_id, "life ID")
        _validate_id(writer_id, "writer ID")
        self._schema()

        def run(tx: ManagedTransaction) -> int:
            state = self._lock_life(tx, life_id, create=True)
            if state is None:
                raise CorruptExperienceStore("life creation failed")
            self._watermarks(state)
            now = self._now(tx)
            owner = state.get("writer_id")
            expires = state.get("lease_until", 0)
            if (
                type(expires) is not int
                or type(state.get("fence")) is not int
                or state["fence"] < 0
                or (
                    owner is not None
                    and (
                        not isinstance(owner, str)
                        or not owner
                        or "lease_until" not in state
                    )
                )
            ):
                raise CorruptExperienceStore("invalid life lease record")
            if owner is not None and expires > now and owner != writer_id:
                raise OwnershipError(f"life {life_id!r} is already claimed")
            fence = state["fence"]
            if owner != writer_id or expires <= now:
                tx.run(
                    "MATCH (l:SophiaMemoryLife {life_id:$life_id}) "
                    "SET l.writer_id=$writer_id, l.fence=l.fence+1 "
                    "REMOVE l.recovery_writer, l.recovery_generation",
                    life_id=life_id,
                    writer_id=writer_id,
                ).consume()
                fence += 1
            self._renew_locked(tx, life_id)
            return cast(int, fence)

        with self._driver.session(database=self._database) as session:
            self._claims[(life_id, writer_id)] = session.execute_write(run)

    def _owned(
        self,
        life_id: str,
        writer_id: str,
        operation: Callable[[ManagedTransaction, dict[str, Any]], _T],
    ) -> _T:
        _validate_id(life_id, "life ID")
        _validate_id(writer_id, "writer ID")
        fence = self._claims.get((life_id, writer_id))
        if fence is None:
            raise OwnershipError(f"writer has no claim on life {life_id!r}")

        def run(tx: ManagedTransaction) -> _T:
            state = self._lock_life(tx, life_id)
            now = self._now(tx)
            if (
                state is None
                or state.get("writer_id") != writer_id
                or state.get("fence") != fence
                or type(state.get("lease_until")) is not int
                or state["lease_until"] <= now
            ):
                raise OwnershipError(f"writer no longer owns life {life_id!r}")
            self._watermarks(state)
            result = operation(tx, state)
            self._renew_locked(tx, life_id)
            return result

        # A verify-only chunk scan must also bound the driver's fetch buffer.
        with self._driver.session(
            database=self._database, fetch_size=_CHUNK_BATCH
        ) as session:
            return session.execute_write(run)

    def renew(self, life_id: str, writer_id: str) -> None:
        self._owned(life_id, writer_id, lambda _tx, _state: None)

    def run_owned(
        self,
        life_id: str,
        writer_id: str,
        operation: Callable[[ManagedTransaction], _T],
    ) -> _T:
        """Apply related Neo4j writes inside the same transaction as the life fence."""
        return self._owned(life_id, writer_id, lambda tx, _state: operation(tx))

    def release(self, life_id: str, writer_id: str) -> None:
        _validate_id(life_id, "life ID")
        _validate_id(writer_id, "writer ID")
        key = (life_id, writer_id)
        fence = self._claims.get(key)
        if fence is None:
            return

        def run(tx: ManagedTransaction) -> None:
            state = self._lock_life(tx, life_id)
            if (
                state is None
                or state.get("writer_id") != writer_id
                or state.get("fence") != fence
            ):
                # Roll back the lock update, even for a stale release request.
                raise OwnershipError(f"writer no longer owns life {life_id!r}")
            tx.run(
                "MATCH (l:SophiaMemoryLife {life_id:$life_id}) "
                "REMOVE l.writer_id, l.lease_until, l.recovery_writer, l.recovery_generation",
                life_id=life_id,
            ).consume()

        try:
            with self._driver.session(database=self._database) as session:
                session.execute_write(run)
        except OwnershipError:
            # Releasing an already surrendered claim is idempotent.
            pass
        self._claims.pop(key, None)

    @staticmethod
    def _journal_record(
        tx: ManagedTransaction,
        life_id: str,
        *,
        event_id: str | None = None,
        sequence: int | None = None,
    ) -> dict[str, Any] | None:
        result = tx.run(
            "MATCH (j:SophiaExperienceJournal {life_id:$life_id}) "
            "WHERE "
            + (
                "j.event_id=$event_id "
                if event_id is not None
                else "j.sequence=$sequence "
            )
            + "RETURN properties(j) AS state",
            life_id=life_id,
            event_id=event_id,
            sequence=sequence,
        ).single()
        return cast(dict[str, Any], result["state"]) if result is not None else None

    @staticmethod
    def _receipt(
        tx: ManagedTransaction, life_id: str, record: Mapping[str, Any], completed: int
    ) -> bytes | None:
        receipt_fields = {"receipt_size", "receipt_digest", "receipt_parts"}
        present = receipt_fields.intersection(record)
        sequence = record["sequence"]
        if sequence <= completed:
            if present != receipt_fields:
                raise CorruptExperienceStore("completed journal record lacks a receipt")
            return read_chunks(tx, life_id, _journal_key(sequence), "receipt", record)
        if present:
            raise CorruptExperienceStore("pending journal record has a receipt")
        return None

    @staticmethod
    def _validate_record(record: Mapping[str, Any], admitted: int) -> tuple[int, str]:
        sequence = record.get("sequence")
        event_id = record.get("event_id")
        if (
            type(sequence) is not int
            or not 1 <= sequence <= admitted
            or not isinstance(event_id, str)
            or not event_id
        ):
            raise CorruptExperienceStore("invalid journal identity or sequence")
        _checked_manifest(record, "payload")
        return sequence, event_id

    def _entry(
        self,
        tx: ManagedTransaction,
        life_id: str,
        record: Mapping[str, Any],
        admitted: int,
        completed: int,
    ) -> JournalEntry:
        sequence, event_id = self._validate_record(record, admitted)
        return JournalEntry(
            sequence,
            event_id,
            read_chunks(tx, life_id, _journal_key(sequence), "payload", record),
            self._receipt(tx, life_id, record, completed),
        )

    @staticmethod
    def _read_life(tx: ManagedTransaction, life_id: str) -> dict[str, Any] | None:
        row = tx.run(
            "MATCH (l:SophiaMemoryLife {life_id:$life_id}) "
            "RETURN properties(l) AS state",
            life_id=life_id,
        ).single()
        return cast(dict[str, Any], row["state"]) if row is not None else None

    def _inspection_record(
        self,
        tx: ManagedTransaction,
        life_id: str,
        record: Mapping[str, Any],
        admitted: int,
        completed: int,
        *,
        include_payload: bool,
    ) -> JournalReadRecord:
        sequence, event_id = self._validate_record(record, admitted)
        # Earlier journals lack the compact metadata projection. Read their
        # checked payload only when scanning a bounded page or selected record.
        if include_payload or "conversation_id" not in record:
            payload = read_chunks(
                tx, life_id, _journal_key(sequence), "payload", record
            )
        else:
            payload = None
        return JournalReadRecord(
            sequence,
            event_id,
            record,
            self._receipt(tx, life_id, record, completed),
            payload,
        )

    def inspect_page(
        self,
        life_id: str,
        *,
        conversation_id: str | None = None,
        request_id: str | None = None,
        after_sequence: int = 0,
        high_watermark: int | None = None,
        limit: int = 50,
        roles: tuple[str, ...] | None = None,
        include_payload: bool = False,
    ) -> JournalReadPage | None:
        """Read a bounded life-ordered page without claiming or renewing a writer."""
        _validate_id(life_id, "life ID")
        if not 1 <= limit <= 200 or after_sequence < 0:
            raise ValueError("invalid journal page")

        def read(tx: ManagedTransaction) -> JournalReadPage | None:
            state = self._read_life(tx, life_id)
            if state is None:
                return None
            admitted, completed = self._watermarks(state)
            upper = admitted if high_watermark is None else high_watermark
            if not after_sequence <= upper <= admitted:
                raise ValueError("journal cursor does not match the retained life")
            records = [
                cast(dict[str, Any], row["state"])
                for row in tx.run(
                    "MATCH (j:SophiaExperienceJournal {life_id:$life_id}) "
                    "WHERE j.sequence > $after AND j.sequence <= $upper "
                    "AND ($conversation_id IS NULL OR "
                    "j.conversation_id IS NULL OR j.conversation_id=$conversation_id) "
                    "AND ($request_id IS NULL OR "
                    "j.request_id IS NULL OR j.request_id=$request_id) "
                    "AND ($roles IS NULL OR j.role IS NULL OR j.role IN $roles) "
                    "RETURN properties(j) AS state ORDER BY j.sequence LIMIT $limit",
                    life_id=life_id,
                    after=after_sequence,
                    upper=upper,
                    conversation_id=conversation_id,
                    request_id=request_id,
                    roles=list(roles) if roles is not None else None,
                    limit=limit + 1,
                )
            ]
            next_sequence = (
                records[limit - 1]["sequence"] if len(records) > limit else None
            )
            return JournalReadPage(
                tuple(
                    self._inspection_record(
                        tx,
                        life_id,
                        record,
                        admitted,
                        completed,
                        include_payload=include_payload,
                    )
                    for record in records[:limit]
                ),
                upper,
                next_sequence,
            )

        with self._driver.session(database=self._database) as session:
            return session.execute_read(read)

    def inspect_entry(self, life_id: str, event_id: str) -> JournalReadRecord | None:
        """Retrieve the one requested immutable journal record and checked payload."""
        _validate_id(life_id, "life ID")
        _validate_id(event_id, "event ID")

        def read(tx: ManagedTransaction) -> JournalReadRecord | None:
            state = self._read_life(tx, life_id)
            if state is None:
                return None
            admitted, completed = self._watermarks(state)
            record = self._journal_record(tx, life_id, event_id=event_id)
            if record is None:
                return None
            return self._inspection_record(
                tx, life_id, record, admitted, completed, include_payload=True
            )

        with self._driver.session(database=self._database) as session:
            return session.execute_read(read)

    def inspect_pending_followups(
        self, life_id: str, *, after_sequence: int = 0, limit: int = 16
    ) -> JournalReadPage | None:
        """Find committed actions lacking a committed output in a bounded page."""
        _validate_id(life_id, "life ID")
        if not 1 <= limit <= 100 or after_sequence < 0:
            raise ValueError("invalid pending action page")

        def read(tx: ManagedTransaction) -> JournalReadPage | None:
            state = self._read_life(tx, life_id)
            if state is None:
                return None
            admitted, completed = self._watermarks(state)
            records = [
                cast(dict[str, Any], row["state"])
                for row in tx.run(
                    "MATCH (a:SophiaExperienceJournal {life_id:$life_id, role:'followup_communication'}) "
                    "WHERE a.source = 'sophia' AND a.experience_kind = 'inference' "
                    "AND a.sequence > $after AND a.sequence <= $completed "
                    "AND NOT EXISTS { MATCH (o:SophiaExperienceJournal {life_id:$life_id}) "
                    "WHERE o.event_id = 'followup-output:' + a.event_id AND o.sequence <= $completed "
                    "AND o.source = 'hermes' AND o.role = 'assistant' AND o.experience_kind = 'output' "
                    "AND a.event_id IN o.related_event_ids } "
                    "RETURN properties(a) AS state ORDER BY a.sequence LIMIT $limit",
                    life_id=life_id,
                    after=after_sequence,
                    completed=completed,
                    limit=limit + 1,
                )
            ]
            return JournalReadPage(
                tuple(
                    self._inspection_record(
                        tx, life_id, record, admitted, completed, include_payload=False
                    )
                    for record in records[:limit]
                ),
                completed,
                records[limit - 1]["sequence"] if len(records) > limit else None,
            )

        with self._driver.session(database=self._database) as session:
            return session.execute_read(read)

    def inspect_conversation_messages(
        self,
        life_id: str,
        conversation_id: str,
        *,
        after_sequence: int = 0,
        limit: int = 50,
    ) -> JournalReadPage | None:
        """Read completed message candidates through a fixed completion watermark.

        Older entries with missing scope or role metadata are included as
        bounded candidates for verification and scope filtering by readback.
        """
        _validate_id(life_id, "life ID")
        _validate_id(conversation_id, "conversation ID")
        if not 1 <= limit <= 100 or after_sequence < 0:
            raise ValueError("invalid conversation page")

        def read(tx: ManagedTransaction) -> JournalReadPage | None:
            state = self._read_life(tx, life_id)
            if state is None:
                return None
            admitted, completed = self._watermarks(state)
            if after_sequence > completed:
                raise ValueError("conversation cursor exceeds completed history")
            records = [
                cast(dict[str, Any], row["state"])
                for row in tx.run(
                    "MATCH (j:SophiaExperienceJournal {life_id:$life_id}) "
                    "WHERE j.sequence > $after AND j.sequence <= $completed "
                    "AND (j.conversation_id IS NULL OR j.conversation_id = $conversation_id) "
                    "AND (j.source IS NULL OR j.source = 'hermes') "
                    "AND (j.role IS NULL OR j.experience_kind IS NULL "
                    "OR (j.role = 'user' AND j.experience_kind = 'observation') "
                    "OR (j.role = 'assistant' AND j.experience_kind = 'output')) "
                    "RETURN properties(j) AS state ORDER BY j.sequence LIMIT $limit",
                    life_id=life_id,
                    conversation_id=conversation_id,
                    after=after_sequence,
                    completed=completed,
                    limit=limit + 1,
                )
            ]
            return JournalReadPage(
                tuple(
                    self._inspection_record(
                        tx, life_id, record, admitted, completed, include_payload=False
                    )
                    for record in records[:limit]
                ),
                completed,
                records[limit - 1]["sequence"] if len(records) > limit else None,
            )

        with self._driver.session(database=self._database) as session:
            return session.execute_read(read)

    def inspect_scopes(
        self,
        kind: Literal["life", "conversation", "request"],
        *,
        life_id: str | None = None,
        conversation_id: str | None = None,
        after_id: str | None = None,
        limit: int = 50,
    ) -> JournalScopePage:
        """List indexed scopes, explicitly indicating legacy coverage gaps."""
        if not 1 <= limit <= 200:
            raise ValueError("invalid scope page limit")
        if kind != "life" and not life_id:
            raise ValueError("life ID is required for journal scopes")
        if kind == "request" and not conversation_id:
            raise ValueError("conversation ID is required for request scopes")

        def read(tx: ManagedTransaction) -> JournalScopePage:
            params: dict[str, Any] = {
                "life_id": life_id,
                "conversation_id": conversation_id,
                "after_id": after_id,
                "limit": limit + 1,
            }
            has_unindexed = False
            if kind == "life":
                rows = tx.run(
                    "MATCH (l:SophiaMemoryLife) "
                    "WHERE ($life_id IS NULL OR l.life_id=$life_id) "
                    "AND ($after_id IS NULL OR l.life_id>$after_id) "
                    "RETURN l.life_id AS identity, l.admitted_sequence AS watermark "
                    "ORDER BY identity LIMIT $limit",
                    **params,
                )
            else:
                field = "conversation_id" if kind == "conversation" else "request_id"
                has_unindexed = (
                    tx.run(
                        "MATCH (j:SophiaExperienceJournal {life_id:$life_id}) "
                        "WHERE j.conversation_id IS NULL OR j.request_id IS NULL "
                        "RETURN 1 AS present LIMIT 1",
                        life_id=life_id,
                    ).single()
                    is not None
                )
                rows = tx.run(
                    "MATCH (j:SophiaExperienceJournal {life_id:$life_id}) "
                    f"WHERE j.{field} IS NOT NULL "
                    "AND ($conversation_id IS NULL OR j.conversation_id=$conversation_id) "
                    f"AND ($after_id IS NULL OR j.{field}>$after_id) "
                    f"RETURN j.{field} AS identity, max(j.sequence) AS watermark "
                    "ORDER BY identity LIMIT $limit",
                    **params,
                )
            scopes = tuple((row["identity"], row["watermark"] or 0) for row in rows)
            return JournalScopePage(
                scopes[:limit],
                scopes[limit - 1][0] if len(scopes) > limit else None,
                has_unindexed,
            )

        with self._driver.session(database=self._database) as session:
            return session.execute_read(read)

    @staticmethod
    def _browse_categories(
        tx: ManagedTransaction, match: str, params: dict[str, Any]
    ) -> dict[str, dict[str, list[dict[str, Any]]]]:
        grouped: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for row in tx.run(
            match + _BROWSE_CATEGORY_AGGREGATES,
            **params,
            category_limit=_BROWSE_CATEGORY_LIMIT + 1,
        ):
            grouped.setdefault(row["identity"], {})[row["dimension"]] = row["counts"]
        return grouped

    @staticmethod
    def _browse_item(
        row: dict[str, Any],
        life_id: str,
        conversation_id: str | None,
        through_sequence: int,
        grouped: dict[str, dict[str, list[dict[str, Any]]]],
    ) -> JournalBrowseItem:
        identity = row["identity"]
        summary = {
            **{key: value for key, value in row.items() if key != "identity"},
            "through_sequence": through_sequence,
            "counts_truncated": False,
        }
        for dimension in (
            "role_counts",
            "experience_kind_counts",
            "source_counts",
            "association_status_counts",
        ):
            counts = grouped.get(identity, {}).get(dimension, [])
            summary[dimension] = {
                item["label"]: item["amount"]
                for item in counts[:_BROWSE_CATEGORY_LIMIT]
            }
            if len(counts) > _BROWSE_CATEGORY_LIMIT:
                summary["counts_truncated"] = True
        return JournalBrowseItem(identity, life_id, conversation_id, summary)

    def _browse_lives(
        self,
        tx: ManagedTransaction,
        life_id: str | None,
        after_id: str | None,
        limit: int,
    ) -> JournalBrowsePage | None:
        lives = []
        for row in tx.run(
            "MATCH (l:SophiaMemoryLife) "
            "WHERE ($life_id IS NULL OR l.life_id=$life_id) "
            "AND ($after_id IS NULL OR l.life_id>$after_id) "
            "RETURN l.life_id AS identity, properties(l) AS state "
            "ORDER BY identity LIMIT $limit",
            life_id=life_id,
            after_id=after_id,
            limit=limit + 1,
        ):
            admitted, completed = self._watermarks(row["state"])
            lives.append(
                {
                    "identity": row["identity"],
                    "through_sequence": admitted,
                    "completed_sequence": completed,
                }
            )
        if not lives and life_id is not None and after_id is None:
            return None
        selected = lives[:limit]
        if not selected:
            return JournalBrowsePage((), None)
        match = (
            "UNWIND $lives AS life "
            "OPTIONAL MATCH (j:SophiaExperienceJournal {life_id:life.identity}) "
            "WHERE j.sequence<=life.through_sequence "
            "WITH life.identity AS identity, life.completed_sequence AS completed, j "
        )
        params: dict[str, Any] = {"lives": selected}
        records = {
            row["identity"]: row.data()
            for row in tx.run(
                match + "RETURN identity, " + _BROWSE_AGGREGATES,
                **params,
            )
        }
        grouped = self._browse_categories(tx, match, params)
        items = tuple(
            self._browse_item(
                records[life["identity"]],
                life["identity"],
                None,
                life["through_sequence"],
                grouped,
            )
            for life in selected
        )
        return JournalBrowsePage(
            items,
            selected[-1]["identity"] if len(lives) > limit else None,
            has_unindexed_records=any(
                item.summary["indexed_count"] < item.summary["occurrence_count"]
                for item in items
            ),
        )

    def inspect_browse(
        self,
        kind: Literal["life", "conversation", "request"],
        *,
        life_id: str | None = None,
        conversation_id: str | None = None,
        request_id: str | None = None,
        after_id: str | None = None,
        after_sequence: int | None = None,
        high_watermark: int | None = None,
        completed_watermark: int | None = None,
        limit: int = 50,
    ) -> JournalBrowsePage | None:
        """Summarize admission metadata, without opening stored payload chunks.

        Child-scope pages retain both life watermarks across the traversal. A
        completion following the first read cannot change an earlier snapshot.
        The chronological index still scans matching history, and category
        aggregation groups all distinct labels before limiting the returned
        distributions. Pagination bounds the response, not the database work.
        """
        if (
            not 1 <= limit <= 200
            or kind not in ("life", "conversation", "request")
            or (kind != "life" and not life_id)
            or (kind == "request" and not conversation_id)
            or (kind == "life" and conversation_id is not None)
            or (kind != "request" and request_id is not None)
        ):
            raise ValueError("invalid browse scope or page limit")
        if kind == "life":
            if any(
                value is not None
                for value in (after_sequence, high_watermark, completed_watermark)
            ):
                raise ValueError("life discovery does not have a sequence cursor")
            with self._driver.session(database=self._database) as session:
                return session.execute_read(
                    self._browse_lives, life_id, after_id, limit
                )

        if (
            (after_id is None) != (after_sequence is None)
            or ((high_watermark is None) != (completed_watermark is None))
            or (after_id is not None and high_watermark is None)
        ):
            raise ValueError("invalid browse cursor")
        assert life_id is not None

        def read(tx: ManagedTransaction) -> JournalBrowsePage | None:
            state = self._read_life(tx, life_id)
            if state is None:
                return None
            admitted, completed = self._watermarks(state)
            upper = admitted if high_watermark is None else high_watermark
            complete = completed if completed_watermark is None else completed_watermark
            if not 0 <= upper <= admitted or not 0 <= complete <= min(upper, completed):
                raise ValueError("browse cursor does not match the retained life")
            if after_sequence is not None and not 1 <= after_sequence <= upper:
                raise ValueError("browse cursor is outside the captured sequence")
            field = "conversation_id" if kind == "conversation" else "request_id"
            match = (
                "MATCH (j:SophiaExperienceJournal {life_id:$life_id}) "
                "WHERE j.sequence <= $upper AND j.conversation_id IS NOT NULL "
                f"AND j.{field} IS NOT NULL "
                "AND ($conversation_id IS NULL OR j.conversation_id=$conversation_id) "
                "AND ($request_id IS NULL OR j.request_id=$request_id) "
            )
            params: dict[str, Any] = {
                "life_id": life_id,
                "upper": upper,
                "completed": complete,
                "conversation_id": conversation_id,
                "request_id": request_id,
                "after_id": after_id,
                "after_sequence": after_sequence,
                "limit": limit + 1,
            }
            # Discover only the chronological scope identities for this page.
            # The full lifetime scan is still required for the keyset order,
            # but expensive per-scope summaries need only cover returned
            # identities, not every intervening scope before LIMIT.
            rows = [
                row.data()
                for row in tx.run(
                    match
                    + f"WITH j.{field} AS identity, min(j.sequence) AS first_sequence "
                    + "WHERE $after_sequence IS NULL OR first_sequence>$after_sequence "
                    "OR (first_sequence=$after_sequence AND identity>$after_id) "
                    "RETURN identity, first_sequence ORDER BY first_sequence, identity LIMIT $limit",
                    **params,
                )
            ]
            selected = rows[:limit]
            summaries: dict[str, dict[str, Any]] = {}
            grouped: dict[str, dict[str, list[dict[str, Any]]]] = {}
            if selected:
                selected_match = match + f"AND j.{field} IN $identities "
                selected_params = {
                    **params,
                    "identities": [row["identity"] for row in selected],
                }
                summaries = {
                    row["identity"]: row.data()
                    for row in tx.run(
                        selected_match
                        + f"WITH j.{field} AS identity, $completed AS completed, j "
                        + "RETURN identity, "
                        + _BROWSE_AGGREGATES,
                        **selected_params,
                    )
                }
                grouped = self._browse_categories(
                    tx,
                    selected_match + f"WITH j.{field} AS identity, j ",
                    selected_params,
                )
            has_more = len(rows) > limit
            next_id = selected[-1]["identity"] if has_more else None
            next_sequence = selected[-1]["first_sequence"] if has_more else None
            items = tuple(
                self._browse_item(
                    summaries[row["identity"]],
                    life_id,
                    row["identity"] if kind == "conversation" else conversation_id,
                    upper,
                    grouped,
                )
                for row in selected
            )
            has_unindexed = (
                tx.run(
                    "MATCH (j:SophiaExperienceJournal {life_id:$life_id}) "
                    "WHERE j.sequence<=$upper AND (j.conversation_id IS NULL OR j.request_id IS NULL) "
                    "AND ($conversation_id IS NULL OR j.conversation_id IS NULL "
                    "OR j.conversation_id=$conversation_id) "
                    "AND ($request_id IS NULL OR j.request_id IS NULL OR j.request_id=$request_id) "
                    "RETURN 1 AS present LIMIT 1",
                    life_id=life_id,
                    upper=upper,
                    conversation_id=conversation_id,
                    request_id=request_id,
                ).single()
                is not None
            )
            return JournalBrowsePage(
                items,
                next_id,
                next_sequence,
                upper,
                complete,
                has_unindexed
                or any(
                    item.summary["indexed_count"] < item.summary["occurrence_count"]
                    for item in items
                ),
            )

        with self._driver.session(database=self._database) as session:
            return session.execute_read(read)

    def _ordered_journal(
        self, tx: ManagedTransaction, life_id: str, admitted: int
    ) -> Iterator[tuple[int, str, dict[str, Any]]]:
        records = [
            cast(dict[str, Any], record["state"])
            for record in tx.run(
                "MATCH (j:SophiaExperienceJournal {life_id:$life_id}) "
                "RETURN properties(j) AS state ORDER BY j.sequence",
                life_id=life_id,
            )
        ]
        if len(records) != admitted:
            raise CorruptExperienceStore(
                "journal entry count disagrees with admission sequence"
            )
        for expected, record in enumerate(records, 1):
            sequence, event_id = self._validate_record(record, admitted)
            if sequence != expected:
                raise CorruptExperienceStore("noncontiguous journal sequence")
            yield sequence, event_id, record

    def _verify_complete_journal(
        self, tx: ManagedTransaction, life_id: str, admitted: int, completed: int
    ) -> None:
        for sequence, _, record in self._ordered_journal(tx, life_id, admitted):
            for _ in _verified_chunks(
                tx, life_id, _journal_key(sequence), "payload", record
            ):
                pass
            self._receipt(tx, life_id, record, completed)

    def append(
        self,
        life_id: str,
        writer_id: str,
        event_id: str,
        payload: bytes,
        metadata: JournalMetadata | None = None,
    ) -> JournalEntry:
        _validate_id(event_id, "event ID")
        _validate_bytes(payload)

        def run(tx: ManagedTransaction, state: dict[str, Any]) -> JournalEntry:
            admitted, completed = self._watermarks(state)
            record = self._journal_record(tx, life_id, event_id=event_id)
            if record is not None:
                entry = self._entry(tx, life_id, record, admitted, completed)
                if entry.payload != payload:
                    raise JournalConflictError(
                        f"conflicting payload for event {event_id!r}"
                    )
                return entry
            if admitted != completed:
                raise JournalConflictError(
                    "complete the pending journal entry before admitting another"
                )
            sequence = admitted + 1
            tx.run(
                "CREATE (j:SophiaExperienceJournal {life_id:$life_id, event_id:$event_id, sequence:$sequence}) "
                "SET j += $manifest, j += $metadata",
                life_id=life_id,
                event_id=event_id,
                sequence=sequence,
                manifest=chunk_manifest(payload, "payload"),
                metadata=metadata.properties() if metadata is not None else {},
            ).consume()
            write_chunks(tx, life_id, _journal_key(sequence), "payload", payload)
            tx.run(
                "MATCH (l:SophiaMemoryLife {life_id:$life_id}) SET l.admitted_sequence=$sequence",
                life_id=life_id,
                sequence=sequence,
            ).consume()
            return JournalEntry(sequence, event_id, payload, None)

        return self._owned(life_id, writer_id, run)

    def complete(
        self, life_id: str, writer_id: str, sequence: int, receipt: bytes
    ) -> None:
        if type(sequence) is not int or sequence < 1:
            raise ValueError("invalid journal sequence")
        _validate_bytes(receipt)

        def run(tx: ManagedTransaction, state: dict[str, Any]) -> None:
            admitted, completed = self._watermarks(state)
            record = self._journal_record(tx, life_id, sequence=sequence)
            if record is None:
                raise JournalConflictError("no such journal sequence")
            self._validate_record(record, admitted)
            previous = self._receipt(tx, life_id, record, completed)
            if previous is not None:
                if previous != receipt:
                    raise JournalConflictError(
                        "conflicting receipt for completed journal entry"
                    )
                return
            if sequence != completed + 1:
                raise JournalConflictError(
                    "journal completion must follow admission order"
                )
            write_chunks(tx, life_id, _journal_key(sequence), "receipt", receipt)
            tx.run(
                "MATCH (j:SophiaExperienceJournal {life_id:$life_id,sequence:$sequence}) "
                "SET j += $manifest "
                "WITH j MATCH (l:SophiaMemoryLife {life_id:$life_id}) "
                "SET l.completed_sequence=$sequence",
                life_id=life_id,
                sequence=sequence,
                manifest=chunk_manifest(receipt, "receipt"),
            ).consume()

        self._owned(life_id, writer_id, run)

    @staticmethod
    def _checkpoint_record(
        tx: ManagedTransaction, life_id: str, generation: Any, completed: int
    ) -> tuple[int, dict[str, Any]]:
        if not isinstance(generation, str) or not generation:
            raise CorruptExperienceStore("invalid checkpoint generation pointer")
        result = tx.run(
            "MATCH (c:SophiaMemoryCheckpoint {life_id:$life_id,generation:$generation}) "
            "RETURN properties(c) AS state",
            life_id=life_id,
            generation=generation,
        ).single()
        if result is None:
            raise CorruptExperienceStore("checkpoint generation is missing")
        state = cast(dict[str, Any], result["state"])
        if state.get("quarantined"):
            raise CorruptExperienceStore("checkpoint generation was quarantined")
        sequence = state.get("sequence")
        if type(sequence) is not int or not 0 <= sequence <= completed:
            raise CorruptExperienceStore(
                "checkpoint covers an invalid journal sequence"
            )
        _, digest, _ = _checked_manifest(state, "payload")
        expected = f"{sequence}:{digest}"
        # Previously stored generations used just sequence and digest. New
        # physical copies include a unique suffix, leaving content identity in
        # the manifest while allowing exact-byte repair of a damaged copy.
        prefix, _, suffix = generation.rpartition(":")
        if generation != expected and not (
            prefix == expected
            and len(suffix) == 32
            and all(c in "0123456789abcdef" for c in suffix)
        ):
            raise CorruptExperienceStore(
                "checkpoint generation disagrees with its manifest"
            )
        return sequence, state

    @classmethod
    def _read_checkpoint(
        cls, tx: ManagedTransaction, life_id: str, generation: Any, completed: int
    ) -> Checkpoint:
        sequence, state = cls._checkpoint_record(tx, life_id, generation, completed)
        return Checkpoint(
            sequence,
            read_chunks(tx, life_id, _checkpoint_key(generation), "payload", state),
        )

    @classmethod
    def _verify_checkpoint(
        cls, tx: ManagedTransaction, life_id: str, generation: Any, completed: int
    ) -> None:
        _, state = cls._checkpoint_record(tx, life_id, generation, completed)
        for _ in _verified_chunks(
            tx, life_id, _checkpoint_key(generation), "payload", state
        ):
            pass

    @staticmethod
    def _quarantine(
        tx: ManagedTransaction, life_id: str, generation: Any, reason: str
    ) -> None:
        if not isinstance(generation, str) or not generation:
            return
        tx.run(
            "MATCH (c:SophiaMemoryCheckpoint {life_id:$life_id,generation:$generation}) "
            "SET c.quarantined=true, c.quarantine_reason=coalesce(c.quarantine_reason,$reason), "
            "c.quarantined_at=coalesce(c.quarantined_at,datetime.realtime())",
            life_id=life_id,
            generation=generation,
            reason=reason,
        ).consume()

    def _verified_checkpoint(
        self,
        tx: ManagedTransaction,
        life_id: str,
        state: Mapping[str, Any],
        completed: int,
    ) -> tuple[Checkpoint | None, str | None]:
        active = state.get("checkpoint_generation")
        previous = state.get("previous_checkpoint_generation")
        if active is None and previous is None:
            return None, None
        try:
            checkpoint = self._read_checkpoint(tx, life_id, active, completed)
        except CorruptExperienceStore as error:
            self._quarantine(tx, life_id, active, "storage_integrity")
            logger.warning(
                "Cannot read active Cliste checkpoint for life %r: %s", life_id, error
            )
            if previous is None or previous == active:
                raise
            try:
                checkpoint = self._read_checkpoint(tx, life_id, previous, completed)
            except CorruptExperienceStore:
                self._quarantine(tx, life_id, previous, "storage_integrity")
                raise
            logger.warning(
                "Restoring previous verified checkpoint for life %r", life_id
            )
            return checkpoint, previous
        return checkpoint, active

    def _prune_checkpoints(
        self, tx: ManagedTransaction, life_id: str, completed: int, keep: list[str]
    ) -> None:
        """Keep the active and prior verified copies, plus damaged evidence.

        Only delete an enumerated, verified checkpoint's own payload chunks. An
        orphan or a checkpoint failing validation is preserved for inspection.
        """
        generations = [
            record["generation"]
            for record in tx.run(
                "MATCH (c:SophiaMemoryCheckpoint {life_id:$life_id}) "
                "WHERE NOT coalesce(c.quarantined,false) AND NOT c.generation IN $keep "
                "RETURN c.generation AS generation",
                life_id=life_id,
                keep=keep,
            )
        ]
        for generation in generations:
            try:
                self._verify_checkpoint(tx, life_id, generation, completed)
            except CorruptExperienceStore:
                self._quarantine(tx, life_id, generation, "storage_integrity")
                logger.warning(
                    "Preserving unreadable historical checkpoint for life %r", life_id
                )
                continue
            tx.run(
                "MATCH (c:SophiaMemoryChunk {life_id:$life_id,record_key:$key,kind:'payload'}) DELETE c",
                life_id=life_id,
                key=_checkpoint_key(generation),
            ).consume()
            tx.run(
                "MATCH (c:SophiaMemoryCheckpoint {life_id:$life_id,generation:$generation}) DELETE c",
                life_id=life_id,
                generation=generation,
            ).consume()

    def load(
        self,
        life_id: str,
        writer_id: str,
        *,
        previous: bool = False,
        genesis: bool = False,
    ) -> StoreState:
        """Load a verified checkpoint and its journal suffix.

        The owner can reject an opaque, hash-valid checkpoint after validating
        its Cliste format or receipts. An explicit prior/genesis read remains
        subject to complete journal validation and records which generation to
        preserve on the next successful checkpoint publication.
        """
        if previous and genesis:
            raise ValueError("choose either previous checkpoint or genesis recovery")

        def run(tx: ManagedTransaction, state: dict[str, Any]) -> StoreState:
            admitted, completed = self._watermarks(state)
            if genesis:
                for candidate in (
                    state.get("checkpoint_generation"),
                    state.get("previous_checkpoint_generation"),
                ):
                    self._quarantine(tx, life_id, candidate, "owner_rejected")
                checkpoint, generation = None, None
                logger.warning(
                    "Verifying complete journal from genesis for life %r", life_id
                )
            elif previous:
                self._quarantine(
                    tx, life_id, state.get("checkpoint_generation"), "owner_rejected"
                )
                generation = state.get("previous_checkpoint_generation")
                try:
                    checkpoint = self._read_checkpoint(
                        tx, life_id, generation, completed
                    )
                except CorruptExperienceStore as error:
                    self._quarantine(tx, life_id, generation, "storage_integrity")
                    logger.warning(
                        "No verified previous checkpoint for life %r (%s); verifying complete journal",
                        life_id,
                        error,
                    )
                    checkpoint, generation = None, None
                else:
                    logger.warning(
                        "Owner requested previous checkpoint for life %r", life_id
                    )
            else:
                checkpoint, generation = self._verified_checkpoint(
                    tx, life_id, state, completed
                )
            recovered = (
                previous or genesis or generation != state.get("checkpoint_generation")
            )
            covered = checkpoint.sequence if checkpoint is not None else 0
            receipts = []
            entries = []
            for sequence, event_id, record in self._ordered_journal(
                tx, life_id, admitted
            ):
                if sequence <= covered:
                    # The checkpoint provides fast restoration, but the journal
                    # remains permanent authoritative material. Verify covered
                    # payload chunks without retaining their bytes in StoreState.
                    for _ in _verified_chunks(
                        tx, life_id, _journal_key(sequence), "payload", record
                    ):
                        pass
                    receipt = self._receipt(tx, life_id, record, completed)
                    if receipt is None:
                        raise CorruptExperienceStore(
                            "checkpoint covers a pending journal entry"
                        )
                    receipts.append((sequence, event_id, receipt))
                else:
                    entries.append(
                        self._entry(tx, life_id, record, admitted, completed)
                    )
            if recovered:
                tx.run(
                    "MATCH (l:SophiaMemoryLife {life_id:$life_id}) "
                    "SET l.recovery_writer=$writer_id, l.recovery_generation=$generation",
                    life_id=life_id,
                    writer_id=writer_id,
                    generation=generation,
                ).consume()
            else:
                tx.run(
                    "MATCH (l:SophiaMemoryLife {life_id:$life_id}) "
                    "REMOVE l.recovery_writer, l.recovery_generation",
                    life_id=life_id,
                ).consume()
            return StoreState(checkpoint, tuple(entries), tuple(receipts), recovered)

        return self._owned(life_id, writer_id, run)

    def checkpoint(self, life_id: str, writer_id: str, checkpoint: Checkpoint) -> None:
        if type(checkpoint.sequence) is not int or checkpoint.sequence < 0:
            raise ValueError("invalid checkpoint sequence")
        _validate_bytes(checkpoint.payload)

        def run(tx: ManagedTransaction, state: dict[str, Any]) -> None:
            admitted, completed = self._watermarks(state)
            if checkpoint.sequence != completed:
                raise JournalConflictError(
                    "checkpoint must cover the latest completed sequence"
                )
            manifest = chunk_manifest(checkpoint.payload, "payload")
            recovery = state.get("recovery_writer") == writer_id
            if recovery:
                previous_generation = state.get("recovery_generation")
                try:
                    previous = (
                        self._read_checkpoint(
                            tx, life_id, previous_generation, completed
                        )
                        if previous_generation is not None
                        else None
                    )
                except CorruptExperienceStore:
                    # The owner already reconstructed the complete memory. A
                    # now-damaged recovery base cannot serve as its fallback.
                    self._quarantine(
                        tx, life_id, previous_generation, "storage_integrity"
                    )
                    self._verify_complete_journal(tx, life_id, admitted, completed)
                    previous, previous_generation = None, None
            else:
                try:
                    previous, previous_generation = self._verified_checkpoint(
                        tx, life_id, state, completed
                    )
                except CorruptExperienceStore:
                    # A live owner with a verified complete journal can supply
                    # a replacement even when no older checkpoint survives.
                    # The failures above already quarantined damaged copies.
                    self._verify_complete_journal(tx, life_id, admitted, completed)
                    previous, previous_generation = None, None
            if (
                previous == checkpoint
                and previous_generation == state.get("checkpoint_generation")
                and not recovery
            ):
                # Retry of an already published, verified active generation.
                # Retention also applies to an older store on its first retry.
                generation = previous_generation
                assert generation is not None
                prior = state.get("previous_checkpoint_generation")
                if prior == generation:
                    prior = None
                if prior is not None:
                    try:
                        self._verify_checkpoint(tx, life_id, prior, completed)
                    except CorruptExperienceStore:
                        self._quarantine(tx, life_id, prior, "storage_integrity")
                        prior = None
                previous_generation = prior
            else:
                # Generation names identify physical snapshots, not just their
                # content. Exact-byte replay can repair a corrupted snapshot
                # while retaining its original node and surviving chunks.
                generation = (
                    f"{checkpoint.sequence}:{manifest['payload_digest']}:{uuid4().hex}"
                )
                tx.run(
                    "CREATE (c:SophiaMemoryCheckpoint "
                    "{life_id:$life_id,generation:$generation,sequence:$sequence}) SET c += $manifest",
                    life_id=life_id,
                    generation=generation,
                    sequence=checkpoint.sequence,
                    manifest=manifest,
                ).consume()
                write_chunks(
                    tx,
                    life_id,
                    _checkpoint_key(generation),
                    "payload",
                    checkpoint.payload,
                )
            if self._read_checkpoint(tx, life_id, generation, completed) != checkpoint:
                raise CorruptExperienceStore("checkpoint staging verification failed")
            # Publish only after the staged data verifies. All chunks and the
            # pointer update share this transaction, so interrupted writes roll back.
            tx.run(
                "MATCH (l:SophiaMemoryLife {life_id:$life_id}) "
                "SET l.checkpoint_generation=$generation, l.previous_checkpoint_generation=$previous "
                "REMOVE l.recovery_writer, l.recovery_generation",
                life_id=life_id,
                generation=generation,
                previous=previous_generation,
            ).consume()
            keep = [generation]
            if previous_generation is not None:
                keep.append(previous_generation)
            self._prune_checkpoints(tx, life_id, completed, keep)

        self._owned(life_id, writer_id, run)
