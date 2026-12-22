"""Durable experience admission and checkpoint storage outside the HCG ontology."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import hashlib
import logging
from typing import Any, Protocol, TypeVar, cast

from neo4j import Driver, ManagedTransaction

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class JournalEntry:
    sequence: int
    event_id: str
    payload: bytes
    receipt: bytes | None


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

    def claim(self, life_id: str, writer_id: str) -> None: ...
    def renew(self, life_id: str, writer_id: str) -> None: ...
    def release(self, life_id: str, writer_id: str) -> None: ...
    def load(
        self,
        life_id: str,
        writer_id: str,
        *,
        previous: bool = False,
        genesis: bool = False,
    ) -> StoreState: ...
    def append(
        self, life_id: str, writer_id: str, event_id: str, payload: bytes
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
)


def _validate_id(value: str, label: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"expected a nonempty {label}")


def _validate_bytes(payload: bytes) -> None:
    if not isinstance(payload, bytes):
        raise TypeError("experience store expects immutable bytes")


def _manifest(payload: bytes, kind: str) -> dict[str, int | str]:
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


def _write_chunks(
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


def _read_chunks(
    tx: ManagedTransaction,
    life_id: str,
    record_key: str,
    kind: str,
    manifest: Mapping[str, Any],
) -> bytes:
    size, digest, count = _checked_manifest(manifest, kind)
    result = tx.run(
        "MATCH (c:SophiaMemoryChunk {life_id:$life_id, record_key:$record_key, kind:$kind}) "
        "RETURN c.position AS position, c.data AS data ORDER BY c.position",
        life_id=life_id,
        record_key=record_key,
        kind=kind,
    )
    payload = bytearray()
    observed = 0
    for chunk in result:
        data = chunk["data"]
        if (
            chunk["position"] != observed
            or observed >= count
            or not isinstance(data, (bytes, bytearray))
            or len(data) != min(_CHUNK_BYTES, size - len(payload))
        ):
            raise CorruptExperienceStore(f"invalid {kind} chunks")
        payload.extend(data)
        observed += 1
    if (
        observed != count
        or len(payload) != size
        or hashlib.sha256(payload).hexdigest() != digest
    ):
        raise CorruptExperienceStore(f"{kind} checksum or chunk count mismatch")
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

        with self._driver.session(database=self._database) as session:
            return session.execute_write(run)

    def renew(self, life_id: str, writer_id: str) -> None:
        self._owned(life_id, writer_id, lambda _tx, _state: None)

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
            return _read_chunks(tx, life_id, _journal_key(sequence), "receipt", record)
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
            _read_chunks(tx, life_id, _journal_key(sequence), "payload", record),
            self._receipt(tx, life_id, record, completed),
        )

    def append(
        self, life_id: str, writer_id: str, event_id: str, payload: bytes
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
                "SET j += $manifest",
                life_id=life_id,
                event_id=event_id,
                sequence=sequence,
                manifest=_manifest(payload, "payload"),
            ).consume()
            _write_chunks(tx, life_id, _journal_key(sequence), "payload", payload)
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
            _write_chunks(tx, life_id, _journal_key(sequence), "receipt", receipt)
            tx.run(
                "MATCH (j:SophiaExperienceJournal {life_id:$life_id,sequence:$sequence}) "
                "SET j += $manifest "
                "WITH j MATCH (l:SophiaMemoryLife {life_id:$life_id}) "
                "SET l.completed_sequence=$sequence",
                life_id=life_id,
                sequence=sequence,
                manifest=_manifest(receipt, "receipt"),
            ).consume()

        self._owned(life_id, writer_id, run)

    @staticmethod
    def _read_checkpoint(
        tx: ManagedTransaction, life_id: str, generation: Any, completed: int
    ) -> Checkpoint:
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
        sequence = state.get("sequence")
        if type(sequence) is not int or not 0 <= sequence <= completed:
            raise CorruptExperienceStore(
                "checkpoint covers an invalid journal sequence"
            )
        _, digest, _ = _checked_manifest(state, "payload")
        if generation != f"{sequence}:{digest}":
            raise CorruptExperienceStore(
                "checkpoint generation disagrees with its manifest"
            )
        return Checkpoint(
            sequence,
            _read_chunks(tx, life_id, _checkpoint_key(generation), "payload", state),
        )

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
            logger.warning(
                "Cannot read active Cliste checkpoint for life %r: %s", life_id, error
            )
            if previous is None or previous == active:
                raise
            checkpoint = self._read_checkpoint(tx, life_id, previous, completed)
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
                checkpoint, generation = None, None
                logger.warning(
                    "Verifying complete journal from genesis for life %r", life_id
                )
            elif previous:
                generation = state.get("previous_checkpoint_generation")
                try:
                    checkpoint = self._read_checkpoint(
                        tx, life_id, generation, completed
                    )
                except CorruptExperienceStore as error:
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
            receipts = []
            entries = []
            for expected, record in enumerate(records, 1):
                sequence, event_id = self._validate_record(record, admitted)
                if sequence != expected:
                    raise CorruptExperienceStore("noncontiguous journal sequence")
                if sequence <= covered:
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
            _, completed = self._watermarks(state)
            if checkpoint.sequence != completed:
                raise JournalConflictError(
                    "checkpoint must cover the latest completed sequence"
                )
            manifest = _manifest(checkpoint.payload, "payload")
            generation = f"{checkpoint.sequence}:{manifest['payload_digest']}"
            recovery = state.get("recovery_writer") == writer_id
            if recovery:
                previous_generation = state.get("recovery_generation")
                previous = (
                    self._read_checkpoint(tx, life_id, previous_generation, completed)
                    if previous_generation is not None
                    else None
                )
            else:
                previous, previous_generation = self._verified_checkpoint(
                    tx, life_id, state, completed
                )
            if previous_generation == generation:
                if previous != checkpoint:
                    raise CorruptExperienceStore(
                        "checkpoint bytes disagree with generation identity"
                    )
                if state.get("checkpoint_generation") == generation and not recovery:
                    return
                # Republish the verified fallback if recovery produced exactly
                # the same bytes. A damaged active generation stays inspectable,
                # but is never selected as the only fallback.
                previous_generation = None
            result = tx.run(
                "MATCH (c:SophiaMemoryCheckpoint {life_id:$life_id,generation:$generation}) "
                "RETURN c.generation AS generation",
                life_id=life_id,
                generation=generation,
            ).single()
            if result is None:
                tx.run(
                    "CREATE (c:SophiaMemoryCheckpoint "
                    "{life_id:$life_id,generation:$generation,sequence:$sequence}) SET c += $manifest",
                    life_id=life_id,
                    generation=generation,
                    sequence=checkpoint.sequence,
                    manifest=manifest,
                ).consume()
                _write_chunks(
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

        self._owned(life_id, writer_id, run)
