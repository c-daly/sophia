"""Durable experience admission and checkpoint storage outside the HCG ontology."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
import hashlib
from io import BufferedReader, BytesIO
import logging
from pathlib import Path
from typing import Any, BinaryIO, Literal, Protocol, TypeVar, cast, runtime_checkable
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


@runtime_checkable
class FileCheckpointStore(Protocol):
    """Optional synchronous upload of a private, completed checkpoint file."""

    def checkpoint_file(
        self, life_id: str, writer_id: str, sequence: int, path: Path
    ) -> None: ...


@dataclass(frozen=True)
class StoreState:
    checkpoint: Checkpoint | None
    entries: tuple[JournalEntry, ...]
    receipts: tuple[tuple[int, str, bytes], ...] = ()
    recovered: bool = False


class ExperienceStore(Protocol):
    """One durable journal per life, with a unique writer identity per owner.

    Every write and run_owned callback must check the live writer and fence
    under the store lock and renew the lease within the same transaction.
    """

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


class AdmissionInProgress(ExperienceStoreError):
    """A live writer is updating the memory used for verified reads."""


class JournalConflictError(ExperienceStoreError):
    """A conflicting event identity, receipt or admission sequence."""


class CorruptExperienceStore(ExperienceStoreError):
    """Stored records do not establish a verified continuing history."""


_T = TypeVar("_T")
_R = TypeVar("_R")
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
    return _manifest(len(payload), hashlib.sha256(payload).hexdigest(), kind)


def _manifest(size: int, digest: str, kind: str) -> dict[str, int | str]:
    return {
        f"{kind}_size": size,
        f"{kind}_digest": digest,
        f"{kind}_parts": (size + _CHUNK_BYTES - 1) // _CHUNK_BYTES,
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
    tx: ManagedTransaction,
    life_id: str,
    record_key: str,
    kind: str,
    payload: bytes,
    *,
    first_position: int = 0,
) -> None:
    """Limit every Bolt write to a fixed number of bounded binary chunks."""
    batch_bytes = _CHUNK_BYTES * _CHUNK_BATCH
    for start in range(0, len(payload), batch_bytes):
        parts = [
            {
                "position": first_position + offset // _CHUNK_BYTES,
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
    return _chunk_stream(
        lambda operation: operation(tx), life_id, record_key, kind, manifest
    )


class _RunTransaction(Protocol):
    def __call__(self, operation: Callable[[ManagedTransaction], _T], /) -> _T: ...


def _batches(data: bytes | BinaryIO) -> Iterator[bytes]:
    batch_bytes = _CHUNK_BYTES * _CHUNK_BATCH
    if isinstance(data, bytes):
        for offset in range(0, len(data), batch_bytes):
            yield data[offset : offset + batch_bytes]
    else:
        while block := data.read(batch_bytes):
            yield block


def _write_batches(
    run: _RunTransaction, life: str, key: str, kind: str, data: bytes | BinaryIO
) -> None:
    """Keep the same immutable batch for every retry of a transaction."""
    for index, batch in enumerate(_batches(data)):
        run(
            lambda tx: write_chunks(
                tx,
                life,
                key,
                kind,
                batch,
                first_position=index * _CHUNK_BATCH,
            )
        )


def _discard_batch(tx: ManagedTransaction, life: str, key: str, kind: str) -> bool:
    """Remove at most one batch of explicitly retired or unpublished data."""
    removed = tx.run(
        "MATCH (c:SophiaMemoryChunk {life_id:$life,record_key:$key,kind:$kind}) "
        "WHERE c.position IS NOT NULL WITH c LIMIT $limit DELETE c RETURN count(*) AS n",
        life=life,
        key=key,
        kind=kind,
        limit=_CHUNK_BATCH,
    ).single(strict=True)["n"]
    return bool(removed < _CHUNK_BATCH)


def _chunk_stream(
    run: _RunTransaction,
    life_id: str,
    record_key: str,
    kind: str,
    manifest: Mapping[str, Any],
) -> Iterator[bytes | bytearray]:
    """Bound each result on the server, including restore under the life lock.

    A Bolt fetch size alone does not bound an ORDER BY on binary properties.
    A range seek on the composite chunk index keeps each page small. Rotation
    commits pages separately. Restore keeps the existing consistent journal read.
    """
    size, digest, count = _checked_manifest(manifest, kind)
    match = "MATCH (c:SophiaMemoryChunk {life_id:$life,record_key:$key,kind:$kind}) "
    params: dict[str, Any] = {"life": life_id, "key": record_key, "kind": kind}

    def page(tx: ManagedTransaction, start: int) -> list[Mapping[str, Any]]:
        if count < _CHUNK_BATCH:
            # The extra row makes an unexpected chunk visible to validation.
            return list(
                tx.run(
                    match
                    + "WITH c LIMIT $limit RETURN c.position AS position, c.data AS data ORDER BY position",
                    params,
                    limit=count + 1,
                )
            )
        if start == 0:
            # Count every position, including missing, negative or extra keys
            # outside the ranges below. Never fetch all their payloads here.
            actual = tx.run(match + "RETURN count(c) AS n", params).single(strict=True)[
                "n"
            ]
            if actual != count:
                raise CorruptExperienceStore(f"{kind} chunk count mismatch")
        return list(
            tx.run(
                match + "WHERE c.position >= $start AND c.position < $end "
                "WITH c LIMIT $limit RETURN c.position AS position, c.data AS data ORDER BY position",
                params,
                start=start,
                end=start + _CHUNK_BATCH,
                limit=_CHUNK_BATCH,
            )
        )

    def rows() -> Iterator[Mapping[str, Any]]:
        for start in range(0, max(count, 1), _CHUNK_BATCH):
            yield from run(lambda tx: page(tx, start))

    yield from _verify_chunk_rows(rows(), kind, size, digest, count)


def _verify_chunk_rows(
    rows: Iterator[Mapping[str, Any]], kind: str, size: int, digest: str, count: int
) -> Iterator[bytes | bytearray]:
    # Hash once per successful page, outside any retryable page transaction.
    checksum = hashlib.sha256()
    length = 0
    observed = 0
    for chunk in rows:
        data = chunk["data"]
        if (
            type(chunk["position"]) is not int
            or chunk["position"] != observed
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
    payload = BytesIO()
    for data in _verified_chunks(tx, life_id, record_key, kind, manifest):
        payload.write(data)
    return payload.getvalue()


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
        tx: ManagedTransaction,
        life_id: str,
        *,
        create: bool = False,
        renew_ms: int | None = None,
    ) -> tuple[dict[str, Any] | None, int]:
        match = (
            "MERGE (l:SophiaMemoryLife {life_id:$life_id}) "
            "ON CREATE SET l.admitted_sequence=0, l.completed_sequence=0, l.fence=0, l.lock=0 "
            if create
            else "MATCH (l:SophiaMemoryLife {life_id:$life_id}) "
        )
        # The dependent property update acquires a Neo4j node write lock before
        # reading ownership. It remains held until this managed transaction ends.
        # Sample the database clock after the lock, including any wait for it.
        # For a standalone renewal, keep the PREVIOUS lease in the snapshot.
        # A failed ownership or watermark check rolls back both updates.
        statement = (
            match + "SET l.lock=coalesce(l.lock,0)+1 "
            "WITH l, properties(l) AS state, datetime.realtime().epochMillis AS now "
        )
        if renew_ms is not None:
            statement += "SET l.lease_until=now+$renew_ms "
        record = tx.run(
            statement + "RETURN state, now", life_id=life_id, renew_ms=renew_ms
        ).single()
        if record is None:
            return None, 0
        return record["state"], record["now"]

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
            "MATCH (l:SophiaMemoryLife {life_id:$life_id}) "
            "SET l.lease_until=datetime.realtime().epochMillis+$duration",
            life_id=life_id,
            duration=self.lease_seconds * 1000,
        ).consume()

    def claim(self, life_id: str, writer_id: str) -> None:
        _validate_id(life_id, "life ID")
        _validate_id(writer_id, "writer ID")
        self._schema()

        def run(tx: ManagedTransaction) -> int:
            state, now = self._lock_life(tx, life_id, create=True)
            if state is None:
                raise CorruptExperienceStore("life creation failed")
            self._watermarks(state)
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

    def _claimed_fence(self, life_id: str, writer_id: str) -> int:
        # Pin the generation across all retries of a managed transaction.
        _validate_id(life_id, "life ID")
        _validate_id(writer_id, "writer ID")
        fence = self._claims.get((life_id, writer_id))
        if fence is None:
            raise OwnershipError(f"writer has no claim on life {life_id!r}")
        return fence

    def _checked_owner(
        self,
        tx: ManagedTransaction,
        life_id: str,
        writer_id: str,
        fence: int,
        *,
        renew: bool = False,
    ) -> dict[str, Any]:
        state, now = self._lock_life(
            tx, life_id, renew_ms=self.lease_seconds * 1000 if renew else None
        )
        if (
            state is None
            or state.get("writer_id") != writer_id
            or state.get("fence") != fence
            or type(state.get("lease_until")) is not int
            or state["lease_until"] <= now
        ):
            raise OwnershipError(f"writer no longer owns life {life_id!r}")
        self._watermarks(state)
        return state

    def _owned(
        self,
        life_id: str,
        writer_id: str,
        operation: Callable[[ManagedTransaction, dict[str, Any]], _T],
    ) -> _T:
        fence = self._claimed_fence(life_id, writer_id)

        def run(tx: ManagedTransaction) -> _T:
            state = self._checked_owner(tx, life_id, writer_id, fence)
            result = operation(tx, state)
            self._renew_locked(tx, life_id)
            return result

        # A verify-only chunk scan must also bound the driver's fetch buffer.
        with self._driver.session(
            database=self._database, fetch_size=_CHUNK_BATCH
        ) as session:
            return session.execute_write(run)

    def renew(self, life_id: str, writer_id: str) -> None:
        fence = self._claimed_fence(life_id, writer_id)
        with self._driver.session(database=self._database) as session:
            session.execute_write(
                self._checked_owner, life_id, writer_id, fence, renew=True
            )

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
            state, _ = self._lock_life(tx, life_id)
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

    def _conversation_records(
        self,
        tx: ManagedTransaction,
        life_id: str,
        records: list[dict[str, Any]],
        admitted: int,
        completed: int,
    ) -> Iterator[JournalReadRecord]:
        """Batch common single-chunk receipts while keeping each manifest authoritative."""
        # Reserve one extra row to detect duplicate or unexpected chunks. The
        # result stays within the same binary bound as a normal chunk read.
        width = _CHUNK_BATCH - 1
        for offset in range(0, len(records), width):
            batch = records[offset : offset + width]
            keys = []
            for record in batch:
                sequence, _ = self._validate_record(record, admitted)
                if sequence > completed:
                    raise CorruptExperienceStore(
                        "conversation exceeds completed history"
                    )
                if record.get("receipt_parts") == 1 and "conversation_id" in record:
                    keys.append(_journal_key(sequence))
            chunks: dict[str, Mapping[str, Any]] = {}
            if keys:
                for row in tx.run(
                    "UNWIND $keys AS key "
                    "MATCH (c:SophiaMemoryChunk {life_id:$life,record_key:key,kind:'receipt'}) "
                    "RETURN key, c.position AS position, c.data AS data LIMIT $limit",
                    life=life_id,
                    keys=keys,
                    limit=len(keys) + 1,
                ):
                    if row["key"] in chunks:
                        raise CorruptExperienceStore("duplicate receipt chunk")
                    chunks[row["key"]] = row
                if chunks.keys() != set(keys):
                    raise CorruptExperienceStore("missing receipt chunk")
            for record in batch:
                key = _journal_key(record["sequence"])
                if key not in chunks:
                    # Legacy records require payload readback. Multipart and
                    # empty receipts keep the existing bounded streaming path.
                    yield self._inspection_record(
                        tx, life_id, record, admitted, completed, include_payload=False
                    )
                    continue
                receipt = b"".join(
                    _verify_chunk_rows(
                        iter((chunks[key],)),
                        "receipt",
                        *_checked_manifest(record, "receipt"),
                    )
                )
                yield JournalReadRecord(
                    record["sequence"], record["event_id"], record, receipt
                )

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
                    self._conversation_records(
                        tx, life_id, records[:limit], admitted, completed
                    )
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
        manifest = chunk_manifest(payload, "payload")

        def publish(tx: ManagedTransaction, sequence: int) -> JournalEntry:
            tx.run(
                "CREATE (j:SophiaExperienceJournal {life_id:$life_id, event_id:$event_id, sequence:$sequence}) "
                "SET j += $manifest, j += $metadata "
                "WITH j MATCH (l:SophiaMemoryLife {life_id:$life_id}) SET l.admitted_sequence=$sequence",
                life_id=life_id,
                event_id=event_id,
                sequence=sequence,
                manifest=manifest,
                metadata=metadata.properties() if metadata is not None else {},
            ).consume()
            return JournalEntry(sequence, event_id, payload, None)

        def run(
            tx: ManagedTransaction, state: dict[str, Any]
        ) -> JournalEntry | _JournalStage:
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
            stage = _JournalStage.begin(
                tx, life_id, state, sequence, "payload", payload
            )
            return stage if stage is not None else publish(tx, sequence)

        result = self._owned(life_id, writer_id, run)
        if isinstance(result, _JournalStage):
            return result.finish(self, writer_id, payload, manifest, publish)
        return result

    def complete(
        self, life_id: str, writer_id: str, sequence: int, receipt: bytes
    ) -> None:
        if type(sequence) is not int or sequence < 1:
            raise ValueError("invalid journal sequence")
        _validate_bytes(receipt)
        manifest = chunk_manifest(receipt, "receipt")

        def publish(tx: ManagedTransaction, sequence: int) -> None:
            tx.run(
                "MATCH (j:SophiaExperienceJournal {life_id:$life_id,sequence:$sequence}) "
                "SET j += $manifest "
                "WITH j MATCH (l:SophiaMemoryLife {life_id:$life_id}) "
                "SET l.completed_sequence=$sequence",
                life_id=life_id,
                sequence=sequence,
                manifest=manifest,
            ).consume()

        def run(tx: ManagedTransaction, state: dict[str, Any]) -> _JournalStage | None:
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
                return None
            if sequence != completed + 1:
                raise JournalConflictError(
                    "journal completion must follow admission order"
                )
            stage = _JournalStage.begin(
                tx, life_id, state, sequence, "receipt", receipt
            )
            if stage is None:
                publish(tx, sequence)
            return stage

        stage = self._owned(life_id, writer_id, run)
        if stage is not None:
            stage.finish(self, writer_id, receipt, manifest, publish)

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

        _CheckpointRotation(self, life_id, writer_id, checkpoint.sequence).save(
            checkpoint.payload
        )

    def checkpoint_file(
        self, life_id: str, writer_id: str, sequence: int, path: Path
    ) -> None:
        """Hash and stage one open file, then verify the stored bytes before publication."""
        if type(sequence) is not int or sequence < 0:
            raise ValueError("invalid checkpoint sequence")
        with path.open("rb") as stream:
            _CheckpointRotation(self, life_id, writer_id, sequence).save(stream)


@dataclass(frozen=True)
class _JournalStage:
    """Reserve the next unpublished payload or receipt under the existing life lock.

    Only a published journal manifest makes its chunks readable. A fresh token
    revokes any interrupted attempt before its partial batches are removed,
    even when a retry uses the same writer and a shorter payload.
    """

    life: str
    sequence: int
    kind: str
    token: str
    fence: int
    replacing: bool

    @classmethod
    def begin(
        cls,
        tx: ManagedTransaction,
        life: str,
        state: Mapping[str, Any],
        sequence: int,
        kind: Literal["payload", "receipt"],
        data: bytes,
    ) -> _JournalStage | None:
        previous = state.get("staging_journal")
        if previous is None and len(data) <= _CHUNK_BYTES * _CHUNK_BATCH:
            write_chunks(tx, life, _journal_key(sequence), kind, data)
            return None

        prefix = f"{sequence}:{kind}:"
        if previous is not None and (
            not isinstance(previous, str) or not previous.startswith(prefix)
        ):
            raise CorruptExperienceStore(
                "journal staging disagrees with the pending write"
            )
        if (
            kind == "payload"
            and Neo4jExperienceStore._journal_record(tx, life, sequence=sequence)
            is not None
        ):
            raise CorruptExperienceStore("journal position is already published")

        token = prefix + uuid4().hex
        tx.run(
            "MATCH (l:SophiaMemoryLife {life_id:$life}) SET l.staging_journal=$token",
            life=life,
            token=token,
        ).consume()
        return cls(life, sequence, kind, token, state["fence"], previous is not None)

    def finish(
        self,
        store: Neo4jExperienceStore,
        writer: str,
        data: bytes,
        manifest: Mapping[str, Any],
        publish: Callable[[ManagedTransaction, int], _T],
    ) -> _T:
        key = _journal_key(self.sequence)
        completed = self.sequence - 1
        admitted = completed if self.kind == "payload" else self.sequence

        def step(operation: Callable[[ManagedTransaction], _R]) -> _R:
            def guarded(tx: ManagedTransaction, state: dict[str, Any]) -> _R:
                if state["fence"] != self.fence:
                    raise OwnershipError("journal writer claim changed")
                if state.get("staging_journal") != self.token or store._watermarks(
                    state
                ) != (admitted, completed):
                    raise JournalConflictError("journal write was superseded")
                return operation(tx)

            return store._owned(self.life, writer, guarded)

        if self.replacing:
            while not step(lambda tx: _discard_batch(tx, self.life, key, self.kind)):
                pass
        _write_batches(step, self.life, key, self.kind, data)

        def commit(tx: ManagedTransaction) -> _T:
            # Verify in bounded pages under the same lock as publication.
            for _ in _verified_chunks(tx, self.life, key, self.kind, manifest):
                pass
            result = publish(tx, self.sequence)
            tx.run(
                "MATCH (l:SophiaMemoryLife {life_id:$life}) REMOVE l.staging_journal",
                life=self.life,
            ).consume()
            return result

        return step(commit)


class _CheckpointRotation:
    """Rotate a full snapshot without keeping its payload in a write transaction.

    Outside the active and fallback pointers, a life can name one unpublished
    chunk set. Only staging can be published and only retirement permits
    deletion. A subsequent save finishes interrupted work without sweeping
    unreferenced chunks or quarantined evidence.
    """

    _GUARDS = (
        "admitted_sequence",
        "completed_sequence",
        "checkpoint_generation",
        "previous_checkpoint_generation",
        "recovery_writer",
        "recovery_generation",
        "staging_checkpoint_generation",
        "retiring_checkpoint_generation",
    )

    def __init__(
        self, store: Neo4jExperienceStore, life_id: str, writer_id: str, sequence: int
    ) -> None:
        self.store = store
        self.life = life_id
        self.writer = writer_id
        self.tip = store._owned(life_id, writer_id, lambda _tx, state: state)
        self.admitted, self.completed = store._watermarks(self.tip)
        if sequence != self.completed:
            raise JournalConflictError(
                "checkpoint must cover the latest completed sequence"
            )

    def _step(self, operation: Callable[[ManagedTransaction], _T]) -> _T:
        """Take the life lock afresh and pin the original claim and journal tip."""

        def run(tx: ManagedTransaction, state: dict[str, Any]) -> _T:
            if state["fence"] != self.tip["fence"]:
                raise OwnershipError("checkpoint writer claim changed")
            if any(state.get(k) != self.tip.get(k) for k in self._GUARDS):
                raise JournalConflictError("life changed during checkpoint rotation")
            return operation(tx)

        return self.store._owned(self.life, self.writer, run)

    def _verify(self, generation: str, manifest: Mapping[str, Any]) -> None:
        for _ in _chunk_stream(
            self._step, self.life, _checkpoint_key(generation), "payload", manifest
        ):
            pass

    def _verified_manifest(self, generation: str) -> dict[str, Any] | None:
        try:
            _, manifest = self._step(
                lambda tx: self.store._checkpoint_record(
                    tx, self.life, generation, self.completed
                )
            )
            self._verify(generation, manifest)
            return manifest
        except CorruptExperienceStore:
            self._step(
                lambda tx: self.store._quarantine(
                    tx, self.life, generation, "storage_integrity"
                )
            )
            logger.warning("Preserving unreadable checkpoint for life %r", self.life)
            return None

    def _discard_work(self) -> None:
        staging = self.tip.get("staging_checkpoint_generation")
        retiring = self.tip.get("retiring_checkpoint_generation")
        if staging is not None and retiring is not None:
            raise CorruptExperienceStore("conflicting checkpoint work pointers")
        generation = staging if staging is not None else retiring
        if generation is None:
            return
        if (
            not isinstance(generation, str)
            or not generation
            or generation
            in (
                self.tip.get("checkpoint_generation"),
                self.tip.get("previous_checkpoint_generation"),
                self.tip.get("recovery_generation"),
            )
        ):
            raise CorruptExperienceStore("invalid checkpoint cleanup pointer")

        if staging is not None:
            # Revoke publication before the first delete, even if a retry
            # starts under the same claim just after the last verification.
            self._step(
                lambda tx: tx.run(
                    "MATCH (l:SophiaMemoryLife {life_id:$life}) "
                    "SET l.retiring_checkpoint_generation=l.staging_checkpoint_generation "
                    "REMOVE l.staging_checkpoint_generation",
                    life=self.life,
                ).consume()
            )
            self.tip["retiring_checkpoint_generation"] = self.tip.pop(
                "staging_checkpoint_generation"
            )

        def discard(tx: ManagedTransaction) -> bool:
            if (
                tx.run(
                    "MATCH (c:SophiaMemoryCheckpoint {life_id:$life,generation:$generation}) "
                    "RETURN c.generation",
                    life=self.life,
                    generation=generation,
                ).single()
                is not None
            ):
                raise CorruptExperienceStore(
                    "cannot discard a checkpoint with a manifest"
                )
            if not _discard_batch(
                tx, self.life, _checkpoint_key(generation), "payload"
            ):
                return False
            tx.run(
                "MATCH (l:SophiaMemoryLife {life_id:$life}) REMOVE l.retiring_checkpoint_generation",
                life=self.life,
            ).consume()
            return True

        while not self._step(discard):
            pass
        self.tip.pop("retiring_checkpoint_generation")

    def _prune(self) -> None:
        keep = [self.tip["checkpoint_generation"]]
        if self.tip.get("previous_checkpoint_generation") is not None:
            keep.append(self.tip["previous_checkpoint_generation"])
        generations = self._step(
            lambda tx: [
                record["generation"]
                for record in tx.run(
                    "MATCH (c:SophiaMemoryCheckpoint {life_id:$life}) "
                    "WHERE NOT coalesce(c.quarantined,false) AND NOT c.generation IN $keep "
                    "RETURN c.generation AS generation",
                    life=self.life,
                    keep=keep,
                )
            ]
        )
        for generation in generations:
            if self._verified_manifest(generation) is None:
                continue
            # Remove the verified manifest and record the deletion intent together.
            # A restart never mistakes a partially deleted copy for damaged evidence.
            self._step(
                lambda tx: tx.run(
                    "MATCH (l:SophiaMemoryLife {life_id:$life}), "
                    "(c:SophiaMemoryCheckpoint {life_id:$life,generation:$generation}) "
                    "WHERE NOT coalesce(c.quarantined,false) "
                    "SET l.retiring_checkpoint_generation=$generation DELETE c RETURN l.life_id",
                    life=self.life,
                    generation=generation,
                ).single(strict=True)
            )
            self.tip["retiring_checkpoint_generation"] = generation
            self._discard_work()

    def _stage(self, generation: str, payload: bytes | BinaryIO) -> None:
        self._step(
            lambda tx: tx.run(
                "MATCH (l:SophiaMemoryLife {life_id:$life}) "
                "SET l.staging_checkpoint_generation=$generation",
                life=self.life,
                generation=generation,
            ).consume()
        )
        self.tip["staging_checkpoint_generation"] = generation
        _write_batches(
            self._step, self.life, _checkpoint_key(generation), "payload", payload
        )

    def _publish(
        self, generation: str, previous: str | None, manifest: Mapping[str, Any] | None
    ) -> None:
        def switch(tx: ManagedTransaction) -> dict[str, Any]:
            if manifest is not None:
                tx.run(
                    "CREATE (c:SophiaMemoryCheckpoint "
                    "{life_id:$life,generation:$generation,sequence:$sequence}) SET c += $manifest",
                    life=self.life,
                    generation=generation,
                    sequence=self.completed,
                    manifest=manifest,
                ).consume()
            record = tx.run(
                "MATCH (l:SophiaMemoryLife {life_id:$life}) "
                "SET l.checkpoint_generation=$generation, l.previous_checkpoint_generation=$previous "
                "REMOVE l.recovery_writer, l.recovery_generation, l.staging_checkpoint_generation "
                "RETURN properties(l) AS state",
                life=self.life,
                generation=generation,
                previous=previous,
            ).single(strict=True)
            return cast(dict[str, Any], record["state"])

        self.tip = self._step(switch)

    def save(self, payload: bytes | BufferedReader) -> None:
        self._discard_work()
        if isinstance(payload, bytes):
            manifest = chunk_manifest(payload, "payload")
        else:
            digest = hashlib.file_digest(payload, "sha256").hexdigest()
            size = payload.seek(0, 2)
            payload.seek(0)
            manifest = _manifest(size, digest, "payload")
        active = self.tip.get("checkpoint_generation")
        prior = self.tip.get("previous_checkpoint_generation")
        recovery = self.tip.get("recovery_writer") == self.writer
        # A format-level rejection may have selected a different base, including
        # genesis. Never promote a rejected generation back to the fallback.
        base = self.tip.get("recovery_generation") if recovery else active
        current = self._verified_manifest(base) if base is not None else None
        if (
            not recovery
            and active is not None
            and current is not None
            and current["sequence"] == self.completed
            and current["payload_digest"] == manifest["payload_digest"]
        ):
            if prior == active or (
                prior is not None and self._verified_manifest(prior) is None
            ):
                prior = None
            self._publish(active, prior, None)
        else:
            if (
                current is None
                and not recovery
                and prior is not None
                and prior != active
            ):
                base = prior
                current = self._verified_manifest(base)
            if base is not None and current is None:
                self._step(
                    lambda tx: self.store._verify_complete_journal(
                        tx, self.life, self.admitted, self.completed
                    )
                )
                base = None
            # Physical copies are unique, including exact-byte repairs.
            generation = f"{self.completed}:{manifest['payload_digest']}:{uuid4().hex}"
            self._stage(generation, payload)
            self._verify(generation, manifest)
            self._publish(generation, base, manifest)
        self._prune()
