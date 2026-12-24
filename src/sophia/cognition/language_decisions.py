"""Retain Sophia's selected language decisions and project them for Hermes.

Selection belongs to the cognitive producer. This boundary checks the actual
retained origin and support, admits the chosen meaning, and publishes the
immutable first decision for the exact observed turn.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from threading import RLock
from typing import Literal, Protocol

from logos_events.language import (
    MAX_DECISION_BYTES,
    GraphEvidence,
    LanguageDecision,
    OccurrenceEvidence,
    decision_key,
    user_generation,
    user_observation_id,
)
from redis import Redis
from redis.exceptions import RedisError

from sophia.cognition.experience import (
    AdmissionReceipt,
    Experience,
    ExperienceKind,
    canonical_json,
)
from sophia.cognition.experience_service import ExperienceCoordinator
from sophia.cognition.experience_store import (
    CorruptExperienceStore,
    JournalConflictError,
    JournalReadPage,
    JournalReadRecord,
)


class InvalidLanguageDecision(ValueError):
    """The decision does not establish its required origin or support."""


class LanguageDecisionConflict(RuntimeError):
    """A committed decision or its delivery slot contains different material."""


class DecisionJournalReader(Protocol):
    def inspect_entry(
        self, life_id: str, event_id: str
    ) -> JournalReadRecord | None: ...

    def inspect_page(
        self,
        life_id: str,
        *,
        after_sequence: int = 0,
        high_watermark: int | None = None,
        limit: int = 50,
    ) -> JournalReadPage | None: ...


ProjectionStatus = Literal[
    "published", "already_published", "unavailable", "retained_revision"
]


@dataclass(frozen=True)
class LanguageDecisionPublication:
    receipt: AdmissionReceipt
    status: ProjectionStatus


# Compare and publish within one Redis operation. Expiry and a concurrently
# published key cannot race the equality check, and an exact retry preserves
# the original expiration rather than refreshing the fast-path opportunity.
_PUBLISH_ONCE = """
local existing = redis.call('GET', KEYS[1])
if existing then
    if existing == ARGV[1] then return 2 end
    return 0
end
redis.call('SET', KEYS[1], ARGV[1], 'NX', 'EX', ARGV[2])
return 1
"""


class LanguageDecisionPublisher:
    """Make a supplied decision durable before its optional fast-path delivery.

    Graph evidence requires a producer-owned snapshot verifier. Occurrence
    evidence is independently checked against the permanent receipt and
    actual retained Cliste material. This service never selects or edits the
    propositions, and an unavailable projection leaves the decision retained.
    """

    def __init__(
        self,
        experiences: ExperienceCoordinator,
        journal: DecisionJournalReader,
        redis_client: Redis,
        *,
        graph_verifier: Callable[[GraphEvidence], bool] | None = None,
        ttl: int = 3600,
    ) -> None:
        if type(ttl) is not int or not 1 <= ttl <= 3600:
            raise ValueError("decision projection TTL must be 1–3600 seconds")
        self._experiences = experiences
        self._journal = journal
        self._redis = redis_client
        self._graph_verifier = graph_verifier
        self._ttl = ttl
        self._lock = RLock()

    def publish(self, decision: LanguageDecision) -> LanguageDecisionPublication:
        """Retain once, then attempt delivery; exact retries may repair the cache."""
        serialized = decision.canonical_json()
        if len(serialized.encode("utf-8")) > MAX_DECISION_BYTES:
            raise InvalidLanguageDecision("decision exceeds projection size limit")
        # Validate the material being retained even if the caller constructed
        # a model by copying unvalidated fields.
        decision = LanguageDecision.model_validate_json(serialized)
        if decision.life_id != self._experiences.life_id:
            raise InvalidLanguageDecision("decision belongs to a different life")
        experience = self._decision_experience(decision)
        with self._lock:
            self._experiences.ensure_ready()
            entry = self._journal.inspect_entry(decision.life_id, decision.decision_id)
            if entry is None:
                self._verify_origin_and_support(decision)
                try:
                    receipt = self._experiences.admit(experience)
                except JournalConflictError as error:
                    raise LanguageDecisionConflict(
                        "conflicting decision identity"
                    ) from error
                # Admission returns a durable receipt. Read the actual retained
                # occurrence before exposing it through the delivery cache.
                if self._experiences.readback(receipt).experience != experience:
                    raise CorruptExperienceStore("retained decision material disagrees")
            else:
                retained, receipt = self._readback(decision.life_id, entry)
                if retained != experience:
                    raise LanguageDecisionConflict(
                        "decision identity already committed"
                    )
            if receipt.sequence <= decision.based_on_sequence:
                raise CorruptExperienceStore("decision precedes its recorded basis")
            if decision.supersedes is not None:
                # A revision is a new cognitive event. This first delivery
                # path cannot silently replace a previously selected reply.
                return LanguageDecisionPublication(receipt, "retained_revision")
            self._experiences.ensure_ready()
            status = self._project(decision)
            return LanguageDecisionPublication(receipt, status)

    @staticmethod
    def _decision_experience(decision: LanguageDecision) -> Experience:
        origins = [decision.user_event_id]
        for item in decision.evidence:
            if isinstance(item, OccurrenceEvidence):
                origins.append(item.event_id)
            elif item.source_event_id is not None:
                origins.append(item.source_event_id)
        if decision.supersedes is not None:
            origins.append(decision.supersedes)
        return Experience(
            life_id=decision.life_id,
            event_id=decision.decision_id,
            conversation_id=decision.conversation_id,
            request_id=decision.request_id,
            kind=ExperienceKind.INFERENCE,
            source="sophia",
            role="language_decision",
            occurred_at=decision.decided_at,
            produced_at=decision.decided_at,
            related_event_ids=tuple(dict.fromkeys(origins)),
            content_json=canonical_json(
                {
                    "kind": "language_decision",
                    "decision": json.loads(decision.canonical_json()),
                    "decision_digest": decision.digest(),
                }
            ),
        )

    def _readback(
        self, life_id: str, entry: JournalReadRecord
    ) -> tuple[Experience, AdmissionReceipt]:
        if entry.receipt is None or entry.payload is None:
            raise InvalidLanguageDecision("required experience is not committed")
        try:
            receipt = AdmissionReceipt.model_validate_json(entry.receipt)
            journal_experience = Experience.from_wire_text(
                json.loads(entry.payload)["experience"]
            )
        except (KeyError, TypeError, ValueError) as error:
            raise CorruptExperienceStore(
                "invalid retained experience record"
            ) from error
        if (receipt.life_id, receipt.event_id, receipt.sequence) != (
            life_id,
            entry.event_id,
            entry.sequence,
        ):
            raise CorruptExperienceStore("retained receipt identity disagrees")
        decoded = self._experiences.readback(receipt)
        if decoded.experience != journal_experience:
            raise CorruptExperienceStore("retained experience disagrees with journal")
        return decoded.experience, receipt

    def read_occurrence(
        self, event_id: str
    ) -> tuple[Experience, AdmissionReceipt] | None:
        """Read an actual committed occurrence in this publisher's continuing life."""
        life_id = self._experiences.life_id
        entry = self._journal.inspect_entry(life_id, event_id)
        return None if entry is None else self._readback(life_id, entry)

    def read_decision(self, decision_id: str) -> LanguageDecision | None:
        """Recover the exact previously selected meaning before attempting a retry."""
        retained = self.read_decision_with_receipt(decision_id)
        return None if retained is None else retained[0]

    def read_decision_with_receipt(
        self, decision_id: str
    ) -> tuple[LanguageDecision, AdmissionReceipt] | None:
        """Recover the actual selected meaning and its verified journal sequence."""
        retained = self.read_occurrence(decision_id)
        if retained is None:
            return None
        experience, receipt = retained
        content = experience.content
        if (
            experience.kind != ExperienceKind.INFERENCE
            or experience.source != "sophia"
            or experience.role != "language_decision"
            or not isinstance(content, dict)
            or content.get("kind") != "language_decision"
        ):
            raise LanguageDecisionConflict(
                "retained identity is not a language decision"
            )
        decision = LanguageDecision.model_validate_json(
            canonical_json(content.get("decision"))
        )
        if (
            content.get("decision_digest") != decision.digest()
            or self._decision_experience(decision) != experience
        ):
            raise CorruptExperienceStore("retained language decision is inconsistent")
        if receipt.sequence <= decision.based_on_sequence:
            raise CorruptExperienceStore(
                "retained decision precedes its recorded basis"
            )
        return decision, receipt

    def _verify_origin_and_support(self, decision: LanguageDecision) -> None:
        # The basis must be a real, completed journal sequence, not a supplied
        # future watermark that could make subsequent evidence look eligible.
        try:
            page = self._journal.inspect_page(
                decision.life_id,
                after_sequence=decision.based_on_sequence - 1,
                high_watermark=decision.based_on_sequence,
                limit=1,
            )
        except ValueError as error:
            raise InvalidLanguageDecision("invalid decision basis sequence") from error
        if (
            page is None
            or not page.records
            or page.records[0].sequence != decision.based_on_sequence
            or page.records[0].receipt is None
        ):
            raise InvalidLanguageDecision("decision basis is not committed")

        verified: dict[str, tuple[Experience, AdmissionReceipt]] = {}

        def prior(event_id: str) -> tuple[Experience, AdmissionReceipt]:
            if event_id not in verified:
                entry = self._journal.inspect_entry(decision.life_id, event_id)
                if entry is None or entry.sequence > decision.based_on_sequence:
                    raise InvalidLanguageDecision(
                        "required evidence is absent from basis"
                    )
                retained = self._readback(decision.life_id, entry)
                if retained[0].occurred_at > decision.decided_at:
                    raise InvalidLanguageDecision(
                        "required evidence postdates decision"
                    )
                verified[event_id] = retained
            return verified[event_id]

        prior(page.records[0].event_id)
        observed, _ = prior(decision.user_event_id)
        if (
            observed.source != "hermes"
            or observed.kind != ExperienceKind.OBSERVATION
            or observed.role != "user"
            or observed.conversation_id != decision.conversation_id
            or observed.request_id != decision.request_id
            or observed.occurred_at > decision.decided_at
            or observed.event_id
            != user_observation_id(decision.conversation_id, decision.request_id)
            or decision.user_generation
            != user_generation(
                observed.conversation_id, observed.request_id, observed.occurred_at
            )
        ):
            raise InvalidLanguageDecision("decision does not match observed user turn")

        for item in decision.evidence:
            if isinstance(item, OccurrenceEvidence):
                if item.life_id != decision.life_id:
                    raise InvalidLanguageDecision(
                        "occurrence belongs to a different life"
                    )
                _, receipt = prior(item.event_id)
                if (item.sequence, item.whole_digest, item.material_members_digest) != (
                    receipt.sequence,
                    receipt.whole_digest,
                    receipt.material_members_digest,
                ):
                    raise InvalidLanguageDecision(
                        "occurrence support disagrees with receipt"
                    )
            else:
                if item.source_event_id is not None:
                    prior(item.source_event_id)
                if self._graph_verifier is None or not self._graph_verifier(item):
                    raise InvalidLanguageDecision(
                        "graph support snapshot is unverified"
                    )

        if decision.supersedes is not None:
            superseded, _ = prior(decision.supersedes)
            content = superseded.content
            if (
                superseded.source != "sophia"
                or superseded.kind != ExperienceKind.INFERENCE
                or superseded.role != "language_decision"
                or not isinstance(content, dict)
                or content.get("kind") != "language_decision"
            ):
                raise InvalidLanguageDecision(
                    "superseded event is not a language decision"
                )
            previous = LanguageDecision.model_validate_json(
                canonical_json(content.get("decision"))
            )
            if (
                previous.decision_id != decision.supersedes
                or previous.life_id != decision.life_id
                or previous.conversation_id != decision.conversation_id
                or previous.request_id != decision.request_id
                or previous.user_event_id != decision.user_event_id
                or previous.user_generation != decision.user_generation
                or previous.decided_at > decision.decided_at
                or content.get("decision_digest") != previous.digest()
            ):
                raise InvalidLanguageDecision(
                    "revision disagrees with superseded decision"
                )

    def _project(self, decision: LanguageDecision) -> ProjectionStatus:
        key = decision_key(
            decision.life_id,
            decision.conversation_id,
            decision.request_id,
            decision.user_generation,
        )
        try:
            outcome = self._redis.eval(
                _PUBLISH_ONCE, 1, key, decision.canonical_json(), self._ttl
            )
        except (RedisError, OSError):
            return "unavailable"
        if outcome == 1:
            return "published"
        if outcome == 2:
            return "already_published"
        if outcome == 0:
            raise LanguageDecisionConflict("fast-path decision projection conflicts")
        raise RuntimeError("unexpected decision projection outcome")
