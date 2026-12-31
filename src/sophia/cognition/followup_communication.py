"""Select a separate evidenced communication after a retained foreground output.

The policy is limited to informative initial decisions that were not explicitly
realized by Hermes. An output occurrence establishes that Hermes generated
material. It carries no proof that a client received that material.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import RLock
from typing import Literal

from logos_events.language import (
    FollowupCommunication,
    assistant_output_id,
    first_decision_id,
    followup_action_id,
    user_generation,
    user_observation_id,
)
from pydantic import ValidationError

from sophia.cognition.experience import (
    AdmissionReceipt,
    Experience,
    ExperienceKind,
    canonical_json,
)
from sophia.cognition.experience_service import ExperienceCoordinator
from sophia.cognition.experience_store import CorruptExperienceStore
from sophia.cognition.language_decisions import (
    LanguageDecisionConflict,
    LanguageDecisionPublisher,
)

logger = logging.getLogger(__name__)

FollowupStatus = Literal[
    "awaiting_output",
    "awaiting_observation",
    "awaiting_decision",
    "ineligible_decision",
    "foreground_consumed",
    "withheld",
    "selected",
    "already_selected",
]


@dataclass(frozen=True)
class FollowupSelectionResult:
    status: FollowupStatus
    reason: str | None = None
    action: FollowupCommunication | None = None
    receipt: AdmissionReceipt | None = None


class FollowupCommunicationSelector:
    """Select once from the same committed observation, decision and output.

    Either arrival order can trigger consideration. Each read addresses the
    exact retained event in the continuing life, so an absent peer or an
    expired Redis projection requires neither a wait nor a history scan.
    """

    def __init__(
        self, experiences: ExperienceCoordinator, publisher: LanguageDecisionPublisher
    ) -> None:
        self._experiences = experiences
        self._publisher = publisher
        self._lock = RLock()

    @staticmethod
    def _withheld(reason: str) -> FollowupSelectionResult:
        logger.warning("Follow-up communication withheld (%s)", reason)
        return FollowupSelectionResult("withheld", reason)

    @staticmethod
    def _action_experience(action: FollowupCommunication) -> Experience:
        decision = action.decision
        return Experience(
            life_id=decision.life_id,
            event_id=action.action_id,
            conversation_id=decision.conversation_id,
            request_id=decision.request_id,
            kind=ExperienceKind.INFERENCE,
            source="sophia",
            role="followup_communication",
            occurred_at=action.selected_at,
            produced_at=action.selected_at,
            related_event_ids=(
                decision.user_event_id,
                decision.decision_id,
                action.foreground_output_event_id,
            ),
            content_json=canonical_json(
                {
                    "kind": "followup_communication",
                    "action": json.loads(action.canonical_json()),
                    "action_digest": action.digest(),
                }
            ),
        )

    def read_action(
        self, action_id: str
    ) -> tuple[FollowupCommunication, AdmissionReceipt] | None:
        """Read and verify the permanent action before exposing it to a consumer."""
        retained = self._publisher.read_occurrence(action_id)
        if retained is None:
            return None
        occurrence, receipt = retained
        return self.verify_action(occurrence, receipt), receipt

    @classmethod
    def verify_action(
        cls, occurrence: Experience, receipt: AdmissionReceipt
    ) -> FollowupCommunication:
        """Validate an already verified occurrence's selected-action material."""
        content = occurrence.content
        if (
            occurrence.kind != ExperienceKind.INFERENCE
            or occurrence.source != "sophia"
            or occurrence.role != "followup_communication"
            or not isinstance(content, dict)
            or content.get("kind") != "followup_communication"
        ):
            raise CorruptExperienceStore("retained identity is not a follow-up action")
        try:
            action = FollowupCommunication.model_validate_json(
                canonical_json(content.get("action"))
            )
        except ValueError as error:
            raise CorruptExperienceStore("invalid retained follow-up action") from error
        if (
            content.get("action_digest") != action.digest()
            or cls._action_experience(action) != occurrence
            or receipt.sequence <= action.based_on_sequence
        ):
            raise CorruptExperienceStore("retained follow-up action is inconsistent")
        return action

    def consider_turn(
        self, conversation_id: str, request_id: str
    ) -> FollowupSelectionResult:
        """Assess a prior foreground output and retain a separately selected action."""
        with self._lock:
            return self._consider_turn(conversation_id, request_id)

    def _consider_turn(
        self, conversation_id: str, request_id: str
    ) -> FollowupSelectionResult:
        life_id = self._experiences.life_id
        output_id = assistant_output_id(conversation_id, request_id)
        retained_output = self._publisher.read_occurrence(output_id)
        if retained_output is None:
            return FollowupSelectionResult("awaiting_output")
        output, output_receipt = retained_output
        user_id = user_observation_id(conversation_id, request_id)
        if (
            output.life_id != life_id
            or output.event_id != output_id
            or output.conversation_id != conversation_id
            or output.request_id != request_id
            or output.source != "hermes"
            or output.role != "assistant"
            or output.kind != ExperienceKind.OUTPUT
            or user_id not in output.related_event_ids
        ):
            return self._withheld("foreground_origin_mismatch")
        payload = output.content
        payload = payload.get("payload") if isinstance(payload, dict) else None
        if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
            return self._withheld("invalid_foreground_payload")

        retained_observation = self._publisher.read_occurrence(user_id)
        if retained_observation is None:
            return FollowupSelectionResult("awaiting_observation")
        observation, observation_receipt = retained_observation
        if (
            observation.life_id != life_id
            or observation.event_id != user_id
            or observation.conversation_id != conversation_id
            or observation.request_id != request_id
            or observation.source != "hermes"
            or observation.role != "user"
            or observation.kind != ExperienceKind.OBSERVATION
            or observation.occurred_at > output.occurred_at
        ):
            return self._withheld("observation_origin_mismatch")

        try:
            generation = user_generation(
                conversation_id, request_id, observation.occurred_at
            )
        except ValueError:
            return self._withheld("invalid_observation_generation")
        decision_id = first_decision_id(
            life_id, conversation_id, request_id, generation
        )
        try:
            retained_decision = self._publisher.read_decision_with_receipt(decision_id)
        except (LanguageDecisionConflict, ValidationError):
            return self._withheld("invalid_retained_decision_identity")
        if retained_decision is None:
            return FollowupSelectionResult("awaiting_decision")
        decision, decision_receipt = retained_decision
        if (
            decision.life_id != life_id
            or decision.conversation_id != conversation_id
            or decision.request_id != request_id
            or decision.user_event_id != user_id
            or decision.user_generation != generation
            or observation_receipt.sequence > decision.based_on_sequence
        ):
            return self._withheld("decision_origin_mismatch")

        if "language_decision_id" in payload or "language_decision_digest" in payload:
            if (
                payload.get("language_decision_id") == decision.decision_id
                and payload.get("language_decision_digest") == decision.digest()
                and decision.decision_id in output.related_event_ids
                and decision.decided_at <= output.occurred_at
                and decision_receipt.sequence < output_receipt.sequence
            ):
                return FollowupSelectionResult("foreground_consumed")
            return self._withheld("inconsistent_foreground_decision_reference")
        if decision.supersedes is not None or decision.act.kind != "inform":
            return FollowupSelectionResult("ineligible_decision")

        # The ordinary provider may independently express similar meaning.
        # This narrow policy selects a separate evidence-backed communication
        # when the output contains no explicit selection identifier; it does
        # not attempt semantic duplicate detection against provider text.
        action_id = followup_action_id(life_id, decision.decision_id, output_id)
        basis = max(decision_receipt.sequence, output_receipt.sequence)
        prior_action = self.read_action(action_id)
        if prior_action is not None:
            action, receipt = prior_action
            if (
                action.decision != decision
                or action.decision_sequence != decision_receipt.sequence
                or action.foreground_output_event_id != output_id
                or action.foreground_output_sequence != output_receipt.sequence
                or action.based_on_sequence != basis
                or action.selected_at < output.occurred_at
            ):
                raise CorruptExperienceStore("retained follow-up basis disagrees")
            return FollowupSelectionResult(
                "already_selected", action=action, receipt=receipt
            )

        selected_at = datetime.now(timezone.utc)
        if selected_at < max(decision.decided_at, output.occurred_at):
            return self._withheld("foreground_or_decision_postdates_selection")
        action = FollowupCommunication(
            action_id=action_id,
            decision=decision,
            decision_sequence=decision_receipt.sequence,
            foreground_output_event_id=output_id,
            foreground_output_sequence=output_receipt.sequence,
            based_on_sequence=basis,
            selected_at=selected_at,
        )
        experience = self._action_experience(action)
        receipt = self._experiences.admit(experience)
        self._publisher.verify_admission(experience, receipt)
        if self.verify_action(experience, receipt) != action:
            raise CorruptExperienceStore("retained follow-up action readback disagrees")
        return FollowupSelectionResult("selected", action=action, receipt=receipt)
