"""Typed boundary for Hermes conversation experiences and proposal processing."""

from __future__ import annotations

import copy
import hashlib
import logging
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import RLock
from typing import TYPE_CHECKING, Any, Callable, Literal
from uuid import uuid4

from logos_events.language import (
    assistant_output_id,
    user_generation,
    user_observation_id,
    user_proposal_id,
)
from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    ValidationError,
    model_validator,
)
from pydantic_core import PydanticSerializationError

from sophia.api.models import HermesProposalRequest
from sophia.cognition.experience import (
    AdmissionReceipt,
    EncodedExperience,
    Experience,
    ExperienceKind,
    canonical_json,
)
from sophia.cognition.experience_service import ExperienceCoordinator
from sophia.cognition.experience_store import JournalConflictError
from sophia.cognition.language_decisions import (
    InvalidLanguageDecision,
    LanguageDecisionConflict,
)
from sophia.cognition.transcript_cache import (
    MAX_QUOTE_CHARS,
    RecollectionQuote,
    TranscriptCache,
)
from sophia.ingestion.association_delivery import (
    AssociationDelivery,
    GraphProcessingResult,
    graph_annotation_event_id,
)
from sophia.ingestion.delivery_errors import ConflictingDelivery, InvalidDelivery
from sophia.ingestion.graph_startup import GraphNotReady
from sophia.ingestion.proposal_processing_store import ProposalProcessingConflict
from sophia.ingestion.proposal_processor import ProposalProcessor
from sophia.ingestion.proposal_recognition import ProposalRecognition

if TYPE_CHECKING:
    from concurrent.futures import ThreadPoolExecutor

    from sophia.cognition.followup_communication import (
        FollowupCommunicationSelector,
        FollowupSelectionResult,
    )
    from sophia.cognition.language_decisions import LanguageDecisionPublication
    from sophia.ingestion.association_store import StoredAssociationPlan
    from sophia.ingestion.language_selection import LanguageSelection

logger = logging.getLogger(__name__)
GENERATION_PATTERN = r"^[0-9]{20}:[0-9a-f]{64}:[0-9]{2}$"
MAX_RECOLLECTIONS = 3
# Milvus stores FLOAT_VECTOR values. Reject values that cannot reach its
# numeric representation before journaling an unprocessable proposal.
_FLOAT32_MAX = 3.4028234663852886e38


def _validate_embedding(record: dict[str, Any], path: str) -> int:
    """Accept omitted or empty vectors and validate any supplied vector."""
    embedding = record.get("embedding")
    if embedding is None:
        return 0
    if not isinstance(embedding, list):
        raise InvalidDelivery(f"{path}.embedding must be a numeric array")
    for value in embedding:
        if (
            type(value) not in (int, float)
            or abs(value) > _FLOAT32_MAX
            or not math.isfinite(value)
        ):
            raise InvalidDelivery(f"{path}.embedding must contain finite numbers")
    return len(embedding)


def _validate_graph_payload(payload: dict[str, Any]) -> None:
    """Validate graph material consumed by the existing processor before admission."""
    document = payload.get("document_embedding")
    if document is not None:
        _validate_embedding(document, "document_embedding")

    for field in ("proposed_nodes", "proposed_edges"):
        dimensions: set[int] = set()
        for index, record in enumerate(payload.get(field) or []):
            path = f"{field}[{index}]"
            properties = record.get("properties")
            if properties is not None and not isinstance(properties, dict):
                raise InvalidDelivery(f"{path}.properties must be an object")
            dimension = _validate_embedding(record, path)
            if field == "proposed_nodes":
                # The processor intentionally ignores missing/blank node names.
                name = record.get("name")
                writable = isinstance(name, str) and bool(name.strip())
            else:
                # IS_A typing is deferred; absent endpoints and blank relations
                # are also skipped before the edge embedding batch is flushed.
                relation = record.get("relation", "RELATED_TO")
                for endpoint in ("source_name", "target_name"):
                    name = record.get(endpoint)
                    if name is not None and not isinstance(name, str):
                        raise InvalidDelivery(f"{path}.{endpoint} must be a string")
                writable = (
                    isinstance(relation, str)
                    and bool(relation.strip())
                    and relation != "IS_A"
                    and bool(record.get("source_name"))
                    and bool(record.get("target_name"))
                )
            if dimension and writable:
                # The processor supplies "unknown" for older payloads without
                # a model and writes vectors from each of these groups together.
                if not isinstance(record.get("model", "unknown"), str):
                    raise InvalidDelivery(f"{path}.model must be a string")
                dimensions.add(dimension)
        if len(dimensions) > 1:
            raise InvalidDelivery(f"{field} embeddings must have consistent dimensions")


def _source_time(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value)
    except (TypeError, ValueError) as error:
        raise InvalidDelivery("invalid proposal source timestamp") from error
    # Older proposals could omit an explicit timezone. Retain their source value
    # in the payload while interpreting the legacy timestamp in UTC.
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed


def _generation(
    conversation_id: str, request_id: str, time: datetime, stage: int
) -> str:
    try:
        elapsed = time.astimezone(timezone.utc) - datetime(
            1970, 1, 1, tzinfo=timezone.utc
        )
    except (OverflowError, ValueError) as error:
        raise InvalidDelivery("invalid context generation timestamp") from error
    micros = (elapsed.days * 86400 + elapsed.seconds) * 1_000_000 + elapsed.microseconds
    if micros < 0:
        raise InvalidDelivery("invalid context generation timestamp")
    token = hashlib.sha256(
        canonical_json([conversation_id, request_id]).encode()
    ).hexdigest()
    return f"{micros:020d}:{token}:{stage:02d}"


class ProposalOrigin(BaseModel):
    """Proposal identity carried through both supported delivery paths."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str = Field(min_length=1)
    kind: Literal["proposal"]
    role: Literal["user", "assistant"]
    conversation_id: str = Field(min_length=1)
    request_id: str = Field(min_length=1)
    occurred_at: AwareDatetime
    produced_at: AwareDatetime | None = None
    related_event_ids: tuple[str, ...] = ()
    generation: str = Field(pattern=GENERATION_PATTERN)


class ConversationDelivery(BaseModel):
    """Versioned wire envelope; transport identity is separate from experience identity."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: Literal[1] = 1
    id: str = Field(min_length=1)
    event_id: str = Field(min_length=1)
    kind: Literal["experience", "proposal"]
    experience_kind: ExperienceKind
    conversation_id: str = Field(min_length=1)
    request_id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    role: str = Field(min_length=1)
    occurred_at: AwareDatetime
    produced_at: AwareDatetime | None = None
    related_event_ids: tuple[str, ...] = ()
    payload: dict[str, JsonValue]
    created_at: AwareDatetime
    generation: str | None = Field(default=None, pattern=GENERATION_PATTERN)

    @model_validator(mode="after")
    def validate_kind(self) -> ConversationDelivery:
        # Pydantic accepts some floating-point values which JSON cannot retain.
        # Detect those at the delivery boundary before mutating memory.
        canonical_json(self.payload)
        if self.kind == "proposal":
            if (
                self.experience_kind != ExperienceKind.PROPOSAL
                or self.generation is None
            ):
                raise ValueError(
                    "proposal delivery requires a proposal experience and a generation"
                )
        elif self.experience_kind == ExperienceKind.PROPOSAL:
            raise ValueError("proposal experiences require proposal delivery")
        elif self.generation is not None and (
            self.experience_kind != ExperienceKind.PROCESSING_RESULT
            or self.payload.get("status") != "failed"
        ):
            raise ValueError(
                "only failed extraction outcomes may publish a non-proposal generation"
            )
        return self

    @classmethod
    def from_message(cls, message: dict[str, Any]) -> ConversationDelivery:
        try:
            if "version" not in message:
                # Previously queued proposals have only transport ID, payload,
                # conversation ID and creation time.
                proposal = HermesProposalRequest.model_validate(message.get("payload"))
                return cls.from_proposal(
                    proposal,
                    transport_id=str(message.get("id") or proposal.proposal_id),
                    conversation_hint=message.get("conversation_id"),
                )
            delivery = cls.model_validate(message)
            if delivery.kind == "proposal":
                proposal = HermesProposalRequest.model_validate(delivery.payload)
                normalized = cls.from_proposal(proposal, transport_id=delivery.id)
                if delivery.model_dump(
                    exclude={"payload", "created_at"}
                ) != normalized.model_dump(exclude={"payload", "created_at"}):
                    raise InvalidDelivery(
                        "proposal envelope disagrees with its retained identity"
                    )
                return normalized.model_copy(update={"created_at": delivery.created_at})
            return delivery
        except ValidationError as error:
            raise InvalidDelivery("invalid conversation delivery envelope") from error

    @classmethod
    def from_proposal(
        cls,
        proposal: HermesProposalRequest,
        *,
        transport_id: str | None = None,
        conversation_hint: str | None = None,
    ) -> ConversationDelivery:
        metadata = proposal.metadata or {}
        try:
            payload = proposal.model_dump(mode="json", exclude_none=True)
            _validate_graph_payload(payload)
            if proposal.query is not None and "language_intent" in metadata:
                raise InvalidDelivery("proposal has two query sources")
            has_query = proposal.query is not None or "language_intent" in metadata
            if has_query and "experience_delivery" not in metadata:
                raise InvalidDelivery("explicit query proposal requires a typed origin")
            if "experience_delivery" in metadata:
                origin = ProposalOrigin.model_validate(metadata["experience_delivery"])
                if metadata.get(
                    "conversation_id", origin.conversation_id
                ) != origin.conversation_id or (
                    conversation_hint is not None
                    and conversation_hint != origin.conversation_id
                ):
                    raise InvalidDelivery(
                        "proposal conversation disagrees with its origin"
                    )
                if (
                    origin.event_id != proposal.proposal_id
                    or origin.request_id != proposal.correlation_id
                ):
                    raise InvalidDelivery("proposal identity disagrees with its origin")
                if has_query:
                    if proposal.source_service != "hermes" or origin.role != "user":
                        raise InvalidDelivery(
                            "explicit query proposal requires a Hermes user origin"
                        )
                    if proposal.proposed_edges:
                        raise InvalidDelivery(
                            "explicit query proposal contains assertion edges"
                        )
                    if proposal.query is not None and (
                        origin.event_id
                        != user_proposal_id(origin.conversation_id, origin.request_id)
                        or origin.related_event_ids
                        != (
                            user_observation_id(
                                origin.conversation_id, origin.request_id
                            ),
                        )
                        or not (proposal.raw_text or "").strip()
                    ):
                        raise InvalidDelivery(
                            "query does not identify its originating observation"
                        )
                return cls(
                    id=transport_id or f"direct-{proposal.proposal_id}",
                    kind="proposal",
                    experience_kind=ExperienceKind.PROPOSAL,
                    source=proposal.source_service,
                    payload=payload,
                    created_at=origin.produced_at or origin.occurred_at,
                    **origin.model_dump(exclude={"kind"}),
                )

            # Legacy proposals have no typed origin. Use the actual supplied
            # correlation and conversation where available, and keep their role
            # explicit as a proposal when a source role is unknown.
            timestamp = _source_time(proposal.generated_at)
            request_id = proposal.correlation_id or proposal.proposal_id
            conversation_id = (
                metadata.get("conversation_id")
                or metadata.get("session_id")
                or conversation_hint
                or request_id
            )
            if not isinstance(conversation_id, str) or not conversation_id.strip():
                raise InvalidDelivery("invalid proposal conversation identity")
            role = metadata.get("role")
            role = role if role in ("user", "assistant") else "proposal"
            return cls(
                id=transport_id or f"direct-{proposal.proposal_id}",
                event_id=proposal.proposal_id,
                kind="proposal",
                experience_kind=ExperienceKind.PROPOSAL,
                conversation_id=conversation_id,
                request_id=request_id,
                source=proposal.source_service,
                role=role,
                occurred_at=timestamp,
                produced_at=timestamp,
                payload=payload,
                created_at=timestamp,
                generation=_generation(
                    conversation_id,
                    request_id,
                    timestamp,
                    1 if role == "assistant" else 0,
                ),
            )
        except PydanticSerializationError as error:
            raise InvalidDelivery("invalid proposal payload") from error
        except ValidationError as error:
            raise InvalidDelivery("invalid proposal delivery origin") from error


def _proposal_material(payload: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Retain actual proposal content and representation identities; vectors stay in HCG/Milvus."""
    material = copy.deepcopy(payload)
    records: list[JsonValue] = [material.get("document_embedding")]
    for field in ("proposed_nodes", "proposed_edges"):
        entries = material.get(field)
        if isinstance(entries, list):
            records.extend(entries)
    for record in records:
        if not isinstance(record, dict):
            continue
        vector = record.get("embedding")
        if isinstance(vector, list):
            del record["embedding"]
            record["embedding_reference"] = {
                "representation": "hermes_dense_embedding",
                "dimension": len(vector),
                "sha256": hashlib.sha256(canonical_json(vector).encode()).hexdigest(),
            }
    return material


@dataclass(frozen=True)
class PreparedDelivery:
    """Ephemeral CPU work. No sequence or clock tick exists yet."""

    delivery: ConversationDelivery
    encoded: EncodedExperience


@dataclass(frozen=True)
class DeliveryOutcome:
    delivery: ConversationDelivery
    receipt: AdmissionReceipt
    context: list[dict[str, Any]] | None = None
    graph_result: dict[str, Any] | None = None
    language_decision: LanguageDecisionPublication | None = None
    followup_communication: FollowupSelectionResult | None = None
    # Keep the original candidates for inspection even when nothing is quotable.
    associations: tuple[AdmissionReceipt, ...] = ()
    recollection: dict[str, Any] | None = None
    speech_pending: bool = False


class ConversationDeliveryCoordinator:
    """One production path for asynchronous and direct cognitive intake."""

    def __init__(
        self,
        experiences: ExperienceCoordinator,
        processor: ProposalProcessor | None,
        associations: AssociationDelivery | None = None,
        language_selection: LanguageSelection | None = None,
        followup_selector: FollowupCommunicationSelector | None = None,
        *,
        processor_factory: Callable[[], ProposalProcessor] | None = None,
        recollection_pool: ThreadPoolExecutor | None = None,
        quote_cache: TranscriptCache | None = None,
    ) -> None:
        self._experiences = experiences
        self._processor = processor
        self._processor_factory = processor_factory
        self._recollection_pool = recollection_pool
        self._quote_cache = quote_cache
        self._associations = associations
        self._language_selection = language_selection
        self._followup_selector = followup_selector
        # Never acquire the graph lock while holding the life intake lock.
        self._lock = RLock()
        self._graph_lock = RLock()

    def ensure_ready(self) -> None:
        self._experiences.ensure_ready()

    def intake_busy(self, busy: bool) -> None:
        self._experiences.intake_busy(busy)

    def _admit(
        self, experience: Experience, prepared: EncodedExperience | None = None
    ) -> AdmissionReceipt:
        try:
            if prepared is not None:
                return self._experiences.admit_prepared(prepared)
            return self._experiences.admit(experience)
        except JournalConflictError as error:
            raise ConflictingDelivery(
                "conflicting logical experience identity"
            ) from error

    def _recollection(
        self,
        observation: Experience,
        receipt: AdmissionReceipt,
        associations: tuple[AdmissionReceipt, ...],
    ) -> dict[str, Any] | None:
        """Quote earlier speech in AM order, independently of proposal processing."""
        try:
            generation = user_generation(
                observation.conversation_id,
                observation.request_id,
                observation.occurred_at,
            )
        except (OverflowError, ValueError):
            # A historical occurrence outside the generation clock stays in AM.
            return None
        candidates = tuple(
            prior
            for prior in associations[:MAX_RECOLLECTIONS]
            if prior.life_id == receipt.life_id
            and prior.sequence < receipt.sequence
            and prior.occurred_at <= observation.occurred_at
        )
        chat = observation.conversation_id
        cached = (
            self._quote_cache.lookup_quotes(chat, candidates)
            if self._quote_cache is not None
            else {}
        )
        decoded = self._experiences.readback_for_recollection(
            candidates, cached.keys(), self._recollection_pool
        )
        evidence = []
        verified = []
        for prior in candidates:
            quote = cached.get(prior.sequence)
            if quote is None:
                earlier = decoded[prior.sequence]
                text = earlier.utterance()
                if (
                    not text
                    or not text[:MAX_QUOTE_CHARS].strip()
                    or earlier.source != "hermes"
                    or earlier.conversation_id != chat
                ):
                    continue
                quote = RecollectionQuote(
                    request_id=earlier.request_id,
                    role=earlier.role,
                    text=text[:MAX_QUOTE_CHARS],
                    truncated=len(text) > MAX_QUOTE_CHARS,
                )
            origin = (
                user_observation_id if quote.role == "user" else assistant_output_id
            )
            if quote.request_id == observation.request_id or prior.event_id != origin(
                chat, quote.request_id
            ):
                continue
            if prior.sequence not in cached:
                verified.append((prior, quote))
            evidence.append(
                {
                    "event_id": prior.event_id,
                    "sequence": prior.sequence,
                    "occurred_at": prior.occurred_at.isoformat(),
                    "source": "hermes",
                    "role": quote.role,
                    "text": quote.text,
                    "truncated": quote.truncated,
                }
            )
        if self._quote_cache is not None and verified:
            self._quote_cache.remember_quotes(chat, verified)
        # The observation occurred at Hermes' turn start, before either proposal.
        # An empty result supersedes stale quotes too.
        return {
            "relation": "recollection",
            "evidence_status": "unverified",
            "cue_event_id": observation.event_id,
            "request_id": observation.request_id,
            "occurred_at": observation.occurred_at.isoformat(),
            "generation": generation,
            "evidence": evidence,
        }

    def process_message(
        self, message: dict[str, Any], *, defer_graph: bool = False
    ) -> DeliveryOutcome:
        """Admit in arrival order. The graph consumer replays the same durable identity."""
        return self._process(
            ConversationDelivery.from_message(message), defer_graph=defer_graph
        )

    def process_proposal(self, proposal: HermesProposalRequest) -> DeliveryOutcome:
        return self._process(ConversationDelivery.from_proposal(proposal))

    def _experience(
        self, delivery: ConversationDelivery, material: dict[str, JsonValue]
    ) -> Experience:
        return Experience(
            life_id=self._experiences.life_id,
            event_id=delivery.event_id,
            conversation_id=delivery.conversation_id,
            request_id=delivery.request_id,
            kind=delivery.experience_kind,
            source=delivery.source,
            role=delivery.role,
            occurred_at=delivery.occurred_at,
            produced_at=delivery.produced_at,
            related_event_ids=delivery.related_event_ids,
            content_json=canonical_json(
                {"payload": material, "generation": delivery.generation}
            ),
        )

    @staticmethod
    def _origin(delivery: ConversationDelivery) -> bool:
        return (
            delivery.source == "hermes"
            and delivery.role == "user"
            and delivery.experience_kind == ExperienceKind.OBSERVATION
            and delivery.event_id
            == user_observation_id(delivery.conversation_id, delivery.request_id)
        )

    def prepare_message(self, message: dict[str, Any]) -> PreparedDelivery:
        delivery = ConversationDelivery.from_message(message)
        material = (
            _proposal_material(delivery.payload)
            if delivery.kind == "proposal"
            else delivery.payload
        )
        experience = self._experience(delivery, material)
        return PreparedDelivery(delivery, self._experiences.prepare(experience))

    def admit_prepared(self, prepared: PreparedDelivery) -> DeliveryOutcome:
        """Only the FIFO intake worker may commit prepared work."""
        return self._process(
            prepared.delivery, defer_graph=True, prepared=prepared.encoded
        )

    def finish_speech(self, message: dict[str, Any]) -> DeliveryOutcome:
        """Resume an admitted utterance at its original cutoff, even after a restart."""
        delivery = ConversationDelivery.from_message(message)
        experience = self._experience(delivery, delivery.payload)
        if delivery.kind != "experience" or experience.utterance() is None:
            raise InvalidDelivery("expected an admitted speech event")
        receipt = self._experiences.admitted_receipt(experience)
        associations = self._experiences.associate(
            receipt, conversation_id=delivery.conversation_id
        )
        raw_origin = self._origin(delivery)
        return DeliveryOutcome(
            delivery,
            receipt,
            context=[] if not raw_origin and delivery.generation is not None else None,
            associations=associations,
            recollection=(
                self._recollection(experience, receipt, associations)
                if raw_origin
                else None
            ),
        )

    def _process(
        self,
        delivery: ConversationDelivery,
        *,
        defer_graph: bool = False,
        prepared: EncodedExperience | None = None,
    ) -> DeliveryOutcome:
        material = (
            _proposal_material(delivery.payload)
            if delivery.kind == "proposal" and prepared is None
            else delivery.payload
        )
        experience = (
            prepared.experience
            if prepared is not None
            else self._experience(delivery, material)
        )
        with self._lock:
            receipt = self._admit(experience, prepared)
            if delivery.kind == "experience":
                is_speech = experience.utterance() is not None
                # Only detached, prefix-bound recall can run later. Decisions
                # and follow-ups remain serialized with the originating turn.
                deferred = is_speech and prepared is not None
                associations = (
                    self._experiences.associate(
                        receipt, conversation_id=delivery.conversation_id
                    )
                    if is_speech and not deferred
                    else ()
                )
                # A failed extraction has no new graph result; its known outcome
                # supersedes the earlier generation without asserting absence of facts.
                raw_origin = self._origin(delivery)
                publication = None
                # The normal observation-first path needs no extra journal read.
                if (
                    raw_origin
                    and self._language_selection is not None
                    and self._experiences.has_admitted(
                        user_proposal_id(delivery.conversation_id, delivery.request_id)
                    )
                ):
                    try:
                        publication = self._language_selection.recover_observation(
                            delivery, self._associations
                        )
                    except (
                        InvalidLanguageDecision,
                        LanguageDecisionConflict,
                        ValidationError,
                    ) as error:
                        self._record_language_failure(delivery, error)
                followup = None
                if self._followup_selector is not None and (
                    publication is not None
                    or (
                        delivery.source == "hermes"
                        and delivery.role == "assistant"
                        and delivery.experience_kind == ExperienceKind.OUTPUT
                        and delivery.event_id
                        == assistant_output_id(
                            delivery.conversation_id, delivery.request_id
                        )
                    )
                ):
                    followup = self._followup_selector.consider_turn(
                        delivery.conversation_id, delivery.request_id
                    )
                return DeliveryOutcome(
                    delivery,
                    receipt,
                    # Late originating observations recover meaning only. They
                    # never publish the older proposal's contextual generation.
                    context=(
                        []
                        if not deferred
                        and not raw_origin
                        and delivery.generation is not None
                        else None
                    ),
                    language_decision=publication,
                    followup_communication=followup,
                    associations=associations,
                    recollection=(
                        self._recollection(experience, receipt, associations)
                        if raw_origin and is_speech and not deferred
                        else None
                    ),
                    speech_pending=deferred,
                )
            if defer_graph:
                return DeliveryOutcome(delivery, receipt)

        # Serialize graph proposals, including direct calls, but let unrelated
        # observations enter memory while a remote graph dependency is slow.
        with self._graph_lock:
            return self._process_graph(delivery, receipt, material)

    def _process_graph(
        self,
        delivery: ConversationDelivery,
        receipt: AdmissionReceipt,
        material: dict[str, JsonValue],
    ) -> DeliveryOutcome:
        try:
            if self._processor is None:
                if self._processor_factory is None:
                    raise RuntimeError("graph processing unavailable")
                # A retained claim can retry once background setup publishes the processor.
                self._processor = self._processor_factory()
            result = self._processor.process(
                delivery.payload,
                processing_id=delivery.event_id,
                recognition=ProposalRecognition(
                    self._experiences,
                    receipt,
                    delivery.conversation_id,
                    delivery.request_id,
                ),
            )
        except ProposalProcessingConflict as error:
            raise ConflictingDelivery("conflicting logical graph proposal") from error
        except GraphNotReady:
            # No graph attempt took place. Keep the admission and its queue claim.
            raise
        except InvalidDelivery:
            # Only explicitly classified source validation failures are permanent.
            # Do not manufacture a failed graph attempt for one rejected delivery.
            raise
        except Exception as error:
            self._record_graph_failure(delivery, error)
            raise

        timestamp = _source_time(result["processing_completed_at"])
        annotation_id = graph_annotation_event_id(delivery.event_id)
        annotation = Experience(
            life_id=self._experiences.life_id,
            event_id=annotation_id,
            conversation_id=delivery.conversation_id,
            request_id=delivery.request_id,
            kind=ExperienceKind.PROCESSING_RESULT,
            source="sophia",
            role="graph_annotation",
            occurred_at=timestamp,
            produced_at=timestamp,
            related_event_ids=(delivery.event_id,),
            content_json=canonical_json(
                {
                    "status": "completed",
                    "proposal_id": delivery.event_id,
                    "result": result,
                }
            ),
        )
        # The graph lock serializes plans. Preparation already limits eligible
        # evidence to the proposal's original receipt sequence, so later speech
        # can enter while bindings and the durable plan are being resolved.
        plan = (
            self._associations.prepare(receipt, annotation, material, result)
            if self._associations is not None
            else None
        )
        # Keep annotation, bound material and language decisions together.
        with self._lock:
            return self._commit_graph(delivery, receipt, annotation, plan, result)

    def _commit_graph(
        self,
        delivery: ConversationDelivery,
        receipt: AdmissionReceipt,
        annotation: Experience,
        plan: StoredAssociationPlan | None,
        result: dict[str, Any],
    ) -> DeliveryOutcome:
        annotation_receipt = self._admit(annotation)
        context = list(result.get("relevant_context", []))
        additional_context: list[dict[str, Any]] = []
        if plan is not None and self._associations is not None:
            additional_context = self._associations.commit(plan, annotation)
            context.extend(additional_context)
        publication = None
        if (
            self._language_selection is not None
            and delivery.role == "user"
            and self._language_selection.has_query(delivery.payload)
        ):
            try:
                publication = self._language_selection.process(
                    delivery,
                    GraphProcessingResult.model_validate(result),
                    annotation_receipt,
                    plan,
                    bool(additional_context),
                )
            except (
                InvalidLanguageDecision,
                LanguageDecisionConflict,
                ValidationError,
            ) as error:
                # The graph and associative processing have already committed.
                # Retain the failure as an actual occurrence and complete the
                # existing delivery instead of indefinitely retrying an invalid act.
                self._record_language_failure(delivery, error, annotation.event_id)
        followup = None
        if publication is not None and self._followup_selector is not None:
            # The decision is already committed, even if its Redis projection
            # is unavailable. If the corresponding output is committed too,
            # assess the evidence-backed follow-up before acknowledging intake.
            followup = self._followup_selector.consider_turn(
                delivery.conversation_id, delivery.request_id
            )
        return DeliveryOutcome(
            delivery,
            receipt,
            context=context,
            graph_result=result,
            language_decision=publication,
            followup_communication=followup,
        )

    def _record_language_failure(
        self,
        delivery: ConversationDelivery,
        error: Exception,
        annotation_id: str | None = None,
    ) -> None:
        now = datetime.now(timezone.utc)
        self._admit(
            Experience(
                life_id=self._experiences.life_id,
                event_id=str(uuid4()),
                conversation_id=delivery.conversation_id,
                request_id=delivery.request_id,
                kind=ExperienceKind.PROCESSING_RESULT,
                source="sophia",
                role="language_selection",
                occurred_at=now,
                produced_at=now,
                related_event_ids=(
                    (delivery.event_id, annotation_id)
                    if annotation_id
                    else (delivery.event_id,)
                ),
                content_json=canonical_json(
                    {"status": "failed", "error_type": type(error).__name__}
                ),
            )
        )
        logger.warning("Language selection failed (%s)", type(error).__name__)

    def _record_graph_failure(
        self, delivery: ConversationDelivery, error: Exception
    ) -> None:
        try:
            now = datetime.now(timezone.utc)
            self._admit(
                Experience(
                    life_id=self._experiences.life_id,
                    event_id=str(uuid4()),
                    conversation_id=delivery.conversation_id,
                    request_id=delivery.request_id,
                    kind=ExperienceKind.PROCESSING_RESULT,
                    source="sophia",
                    role="graph_processing",
                    occurred_at=now,
                    produced_at=now,
                    related_event_ids=(delivery.event_id,),
                    content_json=canonical_json(
                        {
                            "status": "failed",
                            "proposal_id": delivery.event_id,
                            "error_type": type(error).__name__,
                        }
                    ),
                )
            )
        except Exception as failure:
            logger.warning(
                "Could not retain graph processing failure for delivery %s (%s)",
                delivery.event_id,
                type(failure).__name__,
            )
