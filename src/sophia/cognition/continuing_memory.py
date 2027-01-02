"""One continuing Cliste memory owned by a Sophia service lifespan."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, RLock, Thread
from time import monotonic
from typing import TypeVar
from uuid import uuid4

import torch
from cliste.core import Memory
from logos_observability.cognition import CheckpointDetail, CognitiveCorrelation
from neo4j import ManagedTransaction

from sophia.cognition.experience import (
    CODEC_VERSION,
    LEGACY_CODEC_VERSION,
    READABLE_CODECS,
    WIDTH,
    AdmissionReceipt,
    EncodedExperience,
    Experience,
    ExperienceKind,
    ExperienceDecoder,
    ExperienceEncoder,
    RecalledOccurrence,
    vector_rows,
)
from sophia.cognition.experience_content import text_cues
from sophia.cognition.experience_store import (
    AdmissionInProgress,
    Checkpoint,
    CorruptExperienceStore,
    ExperienceStore,
    FileCheckpointStore,
    JournalConflictError,
    JournalEntry,
    JournalMetadata,
    OwnershipError,
    StoreState,
)
from sophia.cognition.tensors import byte_equal, content_digest
from sophia.operational_inspection import OperationalInspectionRecorder

logger = logging.getLogger(__name__)
_T = TypeVar("_T")
ASSOCIATION_RECALL_MINIMUM = 1 - 1e-6


def journal_metadata(experience: Experience) -> JournalMetadata:
    """Index only values actually recorded in the admitted experience."""
    association_status = None
    graph_stored_node_count = graph_stored_edge_count = None
    if experience.source == "sophia":
        if experience.role == "association_query":
            content = experience.content
            if isinstance(content, dict):
                status = content.get("status")
                if isinstance(status, str) and status:
                    association_status = status
        elif experience.role == "graph_annotation":
            content = experience.content
            if isinstance(content, dict) and content.get("status") == "completed":
                result = content.get("result")
                if isinstance(result, dict):
                    nodes = result.get("stored_node_ids")
                    edges = result.get("stored_edge_ids")
                    if (
                        isinstance(nodes, list)
                        and isinstance(edges, list)
                        and all(isinstance(node, str) for node in nodes)
                        and all(isinstance(edge, str) for edge in edges)
                    ):
                        graph_stored_node_count = len(nodes)
                        graph_stored_edge_count = len(edges)
    return JournalMetadata(
        conversation_id=experience.conversation_id,
        request_id=experience.request_id,
        experience_kind=experience.kind.value,
        source=experience.source,
        role=experience.role,
        occurred_at=experience.occurred_at.isoformat(),
        produced_at=(
            experience.produced_at.isoformat() if experience.produced_at else None
        ),
        related_event_ids=experience.related_event_ids,
        association_status=association_status,
        graph_stored_node_count=graph_stored_node_count,
        graph_stored_edge_count=graph_stored_edge_count,
    )


class ContinuingMemory:
    """Serialize live memory mutation with durable journal receipts and recovery."""

    def __init__(
        self,
        store: ExperienceStore,
        life_id: str,
        *,
        checkpoint_interval: int = 64,
        inspection: OperationalInspectionRecorder | None = None,
    ) -> None:
        if not life_id or checkpoint_interval < 1:
            raise ValueError("invalid continuing memory configuration")
        self._store = store
        self._life_id = life_id
        self._writer_id = str(uuid4())
        self._checkpoint_interval = checkpoint_interval
        self._intake_busy = False
        self._inspection = inspection
        self._lock = RLock()
        self._heartbeat_stop = Event()
        self._heartbeat: Thread | None = None
        self._lease_healthy = False
        self._last_renewed = 0.0
        self._closed = False
        self._dirty = True
        self._admitting: Experience | None = None
        self._sequence = 0
        self._checkpoint_sequence = 0
        self._memory: Memory
        self._receipts: dict[str, AdmissionReceipt] = {}
        try:
            self._store.claim(self._life_id, self._writer_id)
            self._lease_healthy = True
            self._last_renewed = monotonic()
            # Renewal must run independently of lengthy checkpoint validation,
            # journal replay, or memory operations protected by the owner lock.
            heartbeat = Thread(
                target=self._maintain_lease, name="sophia-memory-lease", daemon=True
            )
            heartbeat.start()
            self._heartbeat = heartbeat
            self._restore()
        except Exception:
            self._stop_heartbeat()
            try:
                self._store.release(self._life_id, self._writer_id)
            except Exception:
                logger.exception("Failed to release life after memory restore failure")
            raise

    @property
    def life_id(self) -> str:
        return self._life_id

    @property
    def available(self) -> bool:
        return self._has_live_lease() and not self._dirty

    def _has_live_lease(self) -> bool:
        return (
            not self._closed
            and self._lease_healthy
            and monotonic() - self._last_renewed < self._store.lease_seconds
        )

    def check_readable(self, *, transcript: str | None = None) -> int:
        """Return the completed sequence without waiting or renewing the lease."""
        if self.available:
            return self._sequence
        if self._has_live_lease():
            # Only a live append can overlap replay of the completed prefix.
            # A pending utterance in this chat must not look like end of history.
            active = self._admitting
            if (
                transcript is not None
                and active is not None
                and not (
                    active.conversation_id == transcript
                    and active.source == "hermes"
                    and (active.kind, active.role)
                    in {
                        (ExperienceKind.OBSERVATION, "user"),
                        (ExperienceKind.OUTPUT, "assistant"),
                    }
                )
            ):
                return self._sequence
            # Admission holds this lock from before marking memory dirty
            # through publication of the receipt. A failed write can leave
            # it dirty after releasing the lock and needs actual recovery.
            if not self._lock.acquire(blocking=False):
                raise AdmissionInProgress("experience admission in progress")
            try:
                if self.available:
                    return self._sequence
            finally:
                self._lock.release()
        raise OwnershipError("active memory unavailable for readback")

    def _renew_lease(self) -> None:
        try:
            self._store.renew(self._life_id, self._writer_id)
        except Exception:
            self._lease_healthy = False
            raise
        else:
            self._last_renewed = monotonic()
            self._lease_healthy = True

    def _maintain_lease(self) -> None:
        while not self._heartbeat_stop.wait(self._store.lease_seconds / 3):
            try:
                self._renew_lease()
            except Exception:
                logger.exception("Continuing experiential memory lease renewal failed")

    def _stop_heartbeat(self) -> None:
        self._heartbeat_stop.set()
        if self._heartbeat is not None:
            self._heartbeat.join()

    @property
    def sequence(self) -> int:
        with self._lock:
            self._ensure_ready()
            return self._sequence

    @staticmethod
    def _load_checkpoint(checkpoint: Checkpoint | None) -> Memory:
        initial = Memory(dim=WIDTH)
        if checkpoint is None:
            return initial
        with TemporaryDirectory(prefix="sophia-memory-") as directory:
            path = Path(directory) / "memory.pt"
            path.write_bytes(checkpoint.payload)
            memory = Memory.load(path)
        if (
            memory.context.givens != initial.context.givens
            or len(memory) != checkpoint.sequence * 2
        ):
            raise ValueError(
                "checkpoint does not describe the expected continuing memory"
            )
        expected_clock = memory.times[-1] if len(memory) else initial.context.vector
        if not byte_equal(memory.context.vector, expected_clock):
            raise ValueError("checkpoint clock does not match its latest experience")
        return memory

    def _apply(
        self, memory: Memory, encoded: EncodedExperience, sequence: int
    ) -> AdmissionReceipt:
        if (
            encoded.experience.life_id != self._life_id
            or len(memory) != (sequence - 1) * 2
        ):
            raise ValueError("experience does not follow the current life sequence")
        # The inner material whole has its own identity at the current time.
        # Only the enclosing experience advances the continuing clock.
        material_rows = vector_rows(encoded.material)
        material = memory.observe(material_rows, ticks=0)
        cues = vector_rows(encoded.cues, allow_empty=True)
        if (
            encoded.experience.kind == ExperienceKind.THOUGHT
            and encoded.experience.source == "sophia"
            and encoded.experience.role == "desired_state"
            and len(cues) == 2
        ):
            # goal() binds the desired whole, future and need at the current
            # instant. Advance first to preserve the same two-row journal clock.
            memory.advance(1)
            whole = memory.goal(material, cues[0], cues[1])
        else:
            whole = memory.observe(torch.cat((material[None], cues)), ticks=1)
        return AdmissionReceipt(
            life_id=self._life_id,
            event_id=encoded.experience.event_id,
            sequence=sequence,
            codec_version=encoded.codec_version,
            provenance=encoded.verified_provenance(),
            source_digest=encoded.experience.source_digest(),
            whole_digest=content_digest(whole),
            material_digest=content_digest(material),
            material_members_digest=content_digest(material_rows),
            cue_members_digest=content_digest(cues),
            time_digest=content_digest(memory.context.vector),
            occurred_at=encoded.experience.occurred_at,
        )

    def _read_receipt(
        self, sequence: int, event_id: str, payload: bytes
    ) -> AdmissionReceipt:
        receipt = AdmissionReceipt.model_validate_json(payload)
        if (receipt.codec_version != LEGACY_CODEC_VERSION) != (
            receipt.provenance is not None
        ):
            raise ValueError("receipt provenance disagrees with the experience codec")
        if (
            receipt.life_id,
            receipt.event_id,
            receipt.sequence,
        ) != (
            self._life_id,
            event_id,
            sequence,
        ) or receipt.codec_version not in READABLE_CODECS:
            raise ValueError("journal receipt identity or representation is invalid")
        return receipt

    def _verified_base(
        self, state: StoreState
    ) -> tuple[Memory, dict[str, AdmissionReceipt]]:
        memory = self._load_checkpoint(state.checkpoint)
        checkpoint_sequence = state.checkpoint.sequence if state.checkpoint else 0
        receipts: dict[str, AdmissionReceipt] = {}
        if len(state.receipts) != checkpoint_sequence:
            raise ValueError("checkpoint receipt coverage is incomplete")
        times = memory.times
        for expected, (sequence, event_id, payload) in enumerate(state.receipts, 1):
            if sequence != expected:
                raise ValueError("checkpoint receipts are out of order")
            receipt = self._read_receipt(sequence, event_id, payload)
            whole = memory.whole_at(sequence * 2 - 1)
            material = memory.whole_at(sequence * 2 - 2)
            members = memory.parts(whole)
            if (
                content_digest(whole) != receipt.whole_digest
                or content_digest(material) != receipt.material_digest
                or not byte_equal(members[0], material)
                or content_digest(memory.parts(material))
                != receipt.material_members_digest
                or content_digest(members[1:]) != receipt.cue_members_digest
                or content_digest(times[sequence * 2 - 1]) != receipt.time_digest
                or receipt.whole_digest in receipts
            ):
                raise ValueError("checkpoint does not match its durable receipts")
            receipts[receipt.whole_digest] = receipt
        return memory, receipts

    def _restore_base(
        self,
    ) -> tuple[StoreState, Memory, dict[str, AdmissionReceipt]]:
        # A valid storage checksum cannot establish that Cliste can restore the
        # snapshot or that it agrees with the permanent receipts. Try the prior
        # verified generation, then the complete journal if necessary.
        for previous, genesis in ((False, False), (True, False), (False, True)):
            try:
                state = self._store.load(
                    self._life_id, self._writer_id, previous=previous, genesis=genesis
                )
            except CorruptExperienceStore:
                if genesis:
                    raise
                logger.exception(
                    "Invalid experience store generation; trying earlier history"
                )
                continue
            try:
                memory, receipts = self._verified_base(state)
            except Exception:
                if state.checkpoint is None or genesis:
                    raise
                logger.exception("Invalid Cliste checkpoint; trying earlier history")
                continue
            return state, memory, receipts
        raise RuntimeError("No verified continuing memory base")

    def _restore(self) -> None:
        """Rebuild from a verified checkpoint and every ordered journal suffix entry."""
        self._dirty = True
        started = monotonic()
        replayed_count = 0
        size_bytes: int | None = None
        try:
            state, memory, receipts = self._restore_base()
            checkpoint_sequence = state.checkpoint.sequence if state.checkpoint else 0
            size_bytes = len(state.checkpoint.payload) if state.checkpoint else None

            sequence = checkpoint_sequence
            for entry in state.entries:
                sequence += 1
                if entry.sequence != sequence:
                    raise ValueError("journal sequence is incomplete")
                receipt = self._replay(memory, entry)
                if receipt.whole_digest in receipts:
                    raise ValueError("duplicate durable whole identity")
                receipts[receipt.whole_digest] = receipt
                replayed_count += 1

            self._memory = memory
            self._receipts = receipts
            # Both codec migration and clock-relative goals require the
            # original occurrence on redelivery. Index existing receipts only.
            self._by_event = {r.event_id: r for r in receipts.values()}
            self._sequence = sequence
            self._checkpoint_sequence = checkpoint_sequence
            if state.recovered:
                self._checkpoint(force=True)
            self._renew_lease()
            self._dirty = False
        except Exception as error:
            self._observe_checkpoint(
                "restore",
                "failed",
                started,
                size_bytes=size_bytes,
                replayed_count=replayed_count,
                reason=type(error).__name__,
            )
            raise
        self._observe_checkpoint(
            "restore",
            "restored",
            started,
            sequence=sequence,
            size_bytes=size_bytes,
            replayed_count=replayed_count,
            recovered=state.recovered,
        )

    def _replay(self, memory: Memory, entry: JournalEntry) -> AdmissionReceipt:
        encoded = EncodedExperience.from_bytes(entry.payload)
        if encoded.experience.event_id != entry.event_id:
            raise ValueError("journal event does not match its encoded identity")
        receipt = self._apply(memory, encoded, entry.sequence)
        if entry.receipt is None:
            self._store.complete(
                self._life_id, self._writer_id, entry.sequence, receipt.to_bytes()
            )
        else:
            saved = self._read_receipt(entry.sequence, entry.event_id, entry.receipt)
            if saved.source_digest is None:
                # Keep older receipts byte-compatible after strict journal replay.
                receipt = receipt.model_copy(update={"source_digest": None})
            if saved != receipt:
                raise ValueError("replayed memory disagrees with its durable receipt")
        return receipt

    def _ensure_ready(self) -> None:
        if self._closed:
            raise RuntimeError("continuing memory is closed")
        self._renew_lease()
        if self._dirty:
            self._restore()

    def ensure_ready(self) -> None:
        """Fence an application operation against the current continuing owner."""
        with self._lock:
            self._ensure_ready()

    def intake_busy(self, busy: bool) -> None:
        """Coalesce periodic checkpoints through a burst, with a hard replay bound."""
        with self._lock:
            self._intake_busy = busy
            if (
                not busy
                and self._sequence - self._checkpoint_sequence
                >= self._checkpoint_interval
            ):
                self._ensure_ready()
                self._checkpoint()

    def has_admitted(self, event_id: str) -> bool:
        """Test membership in the active owner's committed journal prefix."""
        with self._lock:
            if not self.available:
                raise OwnershipError("active memory unavailable for admission lookup")
            return event_id in self._by_event

    def admitted_receipt(self, event_id: str) -> AdmissionReceipt:
        """Resolve a deferred job against this owner's completed journal prefix."""
        with self._lock:
            if not self.available:
                raise OwnershipError("active memory unavailable for deferred work")
            receipt = self._by_event.get(event_id)
            if receipt is None:
                raise JournalConflictError("deferred event has no admission receipt")
            return receipt

    def run_owned_transaction(
        self, operation: Callable[[ManagedTransaction], _T]
    ) -> _T:
        """Authorize a related Neo4j transaction with the continuing life's fence."""
        with self._lock:
            # Recover first if necessary. The transaction itself fences its
            # callback and renews the writer while holding the database lock.
            if not self.available:
                self._ensure_ready()
        try:
            return self._store.run_owned(self._life_id, self._writer_id, operation)
        except OwnershipError:
            self._lease_healthy = False
            raise

    def admit_goal(self, wanted: Experience, need: torch.Tensor) -> AdmissionReceipt:
        """Form the goal on this life's clock, under the same fence as admission."""
        if (
            wanted.source != "sophia"
            or wanted.kind != ExperienceKind.THOUGHT
            or wanted.role != "desired_state"
        ):
            raise ValueError("expected a desired state")
        with self._lock:
            self._ensure_ready()
            # A retransmission belongs to the original future instant, including
            # after recovery of an append whose acknowledgement was lost.
            prior = self._by_event.get(wanted.event_id)
            if prior is not None:
                saved = ExperienceDecoder().decode(self.readback(prior))
                if (
                    saved.experience != wanted
                    or len(saved.cues) != 2
                    or not byte_equal(saved.cues[1], need)
                ):
                    raise JournalConflictError("conflicting replay of a goal")
                return prior
            # The thought itself takes one tick. Its desired result is still future.
            cues = torch.stack((self._memory.future(2), need))
            return self.admit(ExperienceEncoder().encode(wanted, cues))

    @contextmanager
    def _admission(self, experience: Experience) -> Iterator[None]:
        with self._lock:
            # A new event reaches the store's fenced append before changing
            # live memory. Replays can return without a write. Keep their
            # explicit check, and always recover unhealthy or dirty owners.
            if not self.available or experience.event_id in self._by_event:
                self._ensure_ready()
            # Recovery runs before this scope. Even if a failed write leaves
            # the owner dirty, it cannot leave a readable prefix behind.
            self._admitting = experience
            try:
                yield
            except OwnershipError:
                self._lease_healthy = False
                raise
            finally:
                self._admitting = None

    def admit(self, encoded: EncodedExperience) -> AdmissionReceipt:
        """Commit an event exactly once, resolving ambiguous failures on the next call."""
        if encoded.experience.life_id != self._life_id:
            raise ValueError("experience belongs to a different life")
        if encoded.codec_version != CODEC_VERSION:
            raise ValueError("legacy experiences are only valid for replay")
        encoded.validate()
        with self._admission(encoded.experience):
            prior = self._by_event.get(encoded.experience.event_id)
            if prior is not None and prior.codec_version != CODEC_VERSION:
                retained = ExperienceDecoder().decode(self.readback(prior))
                # Pending legacy graph deliveries no longer submit the old ID cues.
                retired_graph_cues = (
                    prior.codec_version == LEGACY_CODEC_VERSION
                    and encoded.experience.role == "graph_bound_annotation"
                    and not encoded.cues
                )
                if retained.experience != encoded.experience:
                    raise JournalConflictError("conflicting replay of a legacy event")
                if retired_graph_cues or byte_equal(
                    retained.cues, vector_rows(encoded.cues, allow_empty=True)
                ):
                    return prior
                # Turns may predate local cues or use the original region recipe.
                # Preserve the retained occurrence only for an exact derived retry.
                text = encoded.experience.utterance()
                if (
                    text is not None
                    and encoded.derived_text_cues
                    and ExperienceEncoder().encode(encoded.experience).cues
                    == encoded.cues
                    and (
                        not len(retained.cues)
                        or byte_equal(
                            retained.cues,
                            text_cues(text, WIDTH, codec="text-regions-v1"),
                        )
                    )
                ):
                    return prior
                raise JournalConflictError("conflicting replay of a legacy event")
            self._dirty = True
            entry = self._store.append(
                self._life_id,
                self._writer_id,
                encoded.experience.event_id,
                encoded.to_bytes(),
                journal_metadata(encoded.experience),
            )
            if entry.receipt is not None:
                receipt = self._read_receipt(
                    entry.sequence, entry.event_id, entry.receipt
                )
                if self._receipts.get(receipt.whole_digest) != receipt:
                    raise ValueError("retry receipt is missing from live memory")
                self._dirty = False
                return receipt
            if entry.sequence != self._sequence + 1:
                raise ValueError("experience journal is out of sequence")
            receipt = self._apply(self._memory, encoded, entry.sequence)
            self._store.complete(
                self._life_id, self._writer_id, entry.sequence, receipt.to_bytes()
            )
            self._receipts[receipt.whole_digest] = receipt
            self._by_event[receipt.event_id] = receipt
            self._sequence = entry.sequence
            self._dirty = False
            # Redis intake reports idle after its first empty blocking claim.
            # Sustained traffic must still checkpoint. Never relax the store's
            # requirement that a checkpoint covers the exact completed tip.
            interval = self._checkpoint_interval * (2 if self._intake_busy else 1)
            if self._sequence - self._checkpoint_sequence >= interval:
                self._checkpoint()
            return receipt

    def readback(self, receipt: AdmissionReceipt) -> RecalledOccurrence:
        """Read one committed occurrence by its verified receipt without recall."""
        with self._lock:
            if not self.available:
                raise OwnershipError("active occurrence unavailable for readback")
            if (
                receipt.life_id != self._life_id
                or self._receipts.get(receipt.whole_digest) != receipt
            ):
                raise ValueError("receipt is absent from the active life")
            outer_index = receipt.sequence * 2 - 1
            whole = self._memory.whole_at(outer_index)
            inner = self._memory.whole_at(outer_index - 1)
            members = self._memory.parts(whole)
            material = self._memory.parts(inner)
            time_vector = self._memory.time_at(outer_index)
            if (
                content_digest(whole) != receipt.whole_digest
                or content_digest(inner) != receipt.material_digest
                or not byte_equal(members[0], inner)
                or content_digest(material) != receipt.material_members_digest
                or content_digest(members[1:]) != receipt.cue_members_digest
                or content_digest(time_vector) != receipt.time_digest
            ):
                raise ValueError("retained occurrence disagrees with its receipt")
            if not self.available:
                raise OwnershipError("active occurrence unavailable for readback")
            return RecalledOccurrence(
                receipt, material, members[1:], whole, inner, time_vector
            )

    def consolidated_count(self, receipts: list[AdmissionReceipt]) -> int:
        """Count affected wholes with recurring groups in one immutable prefix.

        AM derives the grouping from retained members. Do not add a second
        occurrence for a discovered group or hold the writer while grouping.
        """
        with self._lock:
            self._ensure_ready()
            view = self._memory.read_view()
        count = 0
        for receipt in receipts:
            whole = self.readback(receipt).whole
            if whole is None:
                raise ValueError("missing occurrence for consolidation")
            if any(
                isinstance(member, tuple) for member in view.consolidated_members(whole)
            ):
                count += 1
        return count

    def associate(
        self, receipt: AdmissionReceipt, *, cues: torch.Tensor | None = None
    ) -> tuple[AdmissionReceipt, ...]:
        """Recall earlier wholes sharing a cue, ordered by Cliste's joint evidence.

        Preserve weak links and ties as candidates. Limit the history to the
        original prefix even if a delivery is retried after other admissions.
        A supplied question is transient. It never changes the admitted rows.
        """
        with self._lock:
            self._ensure_ready()
            if cues is None:
                cues = self.readback(receipt).cues
            elif self._receipts.get(receipt.whole_digest) != receipt:
                raise ValueError("association cutoff is absent from the active life")
            if not len(cues):
                return ()
            view = self._memory.read_view()

        # Cliste scores each question member against each experience. Each journal
        # entry owns two occurrences, inner material followed by the outer whole.
        # Score outside the writer lock so new observations can still enter.
        scores = view.scores(cues, experiences=True)[
            :, 1 : 2 * (receipt.sequence - 1) : 2
        ]
        positions = (
            (scores >= ASSOCIATION_RECALL_MINIMUM).any(dim=0).nonzero().flatten()
        )
        strengths = scores.index_select(1, positions).mean(dim=0)
        order = positions[strengths.argsort(descending=True, stable=True)].tolist()

        # Hash the detached prefix before taking the final ownership fence.
        # No live state is touched during this potentially lengthy scan.
        matches = [
            (index, content_digest(view.whole_at(2 * index + 1))) for index in order
        ]
        with self._lock:
            self._ensure_ready()
            if self._receipts.get(receipt.whole_digest) != receipt:
                raise ValueError("association cutoff changed during scoring")
            earlier = []
            for index, digest in matches:
                prior = self._receipts[digest]
                if prior.sequence != index + 1:
                    raise ValueError("association disagrees with the retained sequence")
                earlier.append(prior)
            return tuple(earlier)

    def recall(
        self, cues: torch.Tensor, *, minimum: float = ASSOCIATION_RECALL_MINIMUM
    ) -> tuple[RecalledOccurrence, ...]:
        """Return actual earlier outer wholes selected by Cliste's generic recall."""
        with self._lock:
            self._ensure_ready()
            answers = self._memory.recall(cues, experiences=True, minimum=minimum)
            results = []
            for whole in answers:
                receipt = self._receipts.get(content_digest(whole))
                if receipt is not None:
                    members = self._memory.parts(whole)
                    material = self._memory.parts(members[0])
                    if (
                        content_digest(members[0]) != receipt.material_digest
                        or content_digest(material) != receipt.material_members_digest
                        or content_digest(members[1:]) != receipt.cue_members_digest
                    ):
                        raise ValueError(
                            "recalled whole disagrees with its durable receipt"
                        )
                    results.append(RecalledOccurrence(receipt, material, members[1:]))
            # A slow recall may have crossed a lease expiry; reject stale answers.
            self._renew_lease()
            return tuple(results)

    def _observe_checkpoint(
        self,
        operation: str,
        status: str,
        started: float,
        *,
        sequence: int | None = None,
        size_bytes: int | None = None,
        replayed_count: int | None = None,
        recovered: bool | None = None,
        reason: str | None = None,
    ) -> None:
        if self._inspection is None:
            return
        try:
            verified_sequence = sequence if sequence and sequence > 0 else None
            self._inspection.record(
                CheckpointDetail(
                    operation=operation,
                    status=status,
                    sequence=verified_sequence,
                    size_bytes=size_bytes,
                    replayed_count=replayed_count,
                    recovered=recovered,
                    duration_ms=(monotonic() - started) * 1000,
                ),
                status,
                CognitiveCorrelation(life_id=self._life_id, sequence=verified_sequence),
                reason=reason,
            )
        except Exception:
            self._inspection.note_drop()

    def _checkpoint(self, *, force: bool = False) -> None:
        if self._sequence == self._checkpoint_sequence and not force:
            return
        started = monotonic()
        size_bytes: int | None = None
        try:
            with TemporaryDirectory(prefix="sophia-memory-") as directory:
                path = Path(directory) / "memory.pt"
                self._memory.save(path)
                if isinstance(self._store, FileCheckpointStore):
                    size_bytes = path.stat().st_size
                    self._store.checkpoint_file(
                        self._life_id, self._writer_id, self._sequence, path
                    )
                else:
                    checkpoint = Checkpoint(self._sequence, path.read_bytes())
                    size_bytes = len(checkpoint.payload)
                    self._store.checkpoint(self._life_id, self._writer_id, checkpoint)
        except Exception as error:
            self._observe_checkpoint(
                "write",
                "serialization_failed" if size_bytes is None else "commit_uncertain",
                started,
                sequence=self._sequence,
                size_bytes=size_bytes,
                reason=type(error).__name__,
            )
            raise
        self._checkpoint_sequence = self._sequence
        self._observe_checkpoint(
            "write",
            "committed",
            started,
            sequence=self._sequence,
            size_bytes=size_bytes,
        )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            try:
                self._ensure_ready()
                self._checkpoint()
            finally:
                self._closed = True
                self._stop_heartbeat()
                self._store.release(self._life_id, self._writer_id)
