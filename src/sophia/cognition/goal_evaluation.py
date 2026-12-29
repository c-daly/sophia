"""Evaluate a proposed action or subgoal in the context of its active goal."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from cliste.core.credit import Grade, Reply, appraise, grade, practice
from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError, model_validator

from sophia.cognition.experience import (
    WIDTH,
    Experience,
    ExperienceKind,
    canonical_json,
)
from sophia.cognition.experience_content import content_cue, separate
from sophia.cognition.experience_service import ExperienceCoordinator

Facts = dict[str, Any]


def material(facts: Facts) -> Facts:
    """Exclude infrastructure handles from both the cue and the decoded comparison."""
    values, _ = separate(facts)
    if not isinstance(values, dict) or not values:
        raise ValueError("expected observable facts")
    return values


def matches(observed: Facts, wanted: Facts) -> bool:
    """Allow a partial desired state. Preserve distinctions such as false versus 0."""
    return all(
        key in observed and canonical_json(observed[key]) == canonical_json(value)
        for key, value in wanted.items()
    )


class Appraisal(BaseModel):
    """The judgment is committed before dispatch, without access to the outcome."""

    model_config = ConfigDict(extra="forbid", strict=True)
    present: dict[str, JsonValue]
    wanted: dict[str, JsonValue]
    choice: dict[str, JsonValue]
    reply: Reply

    @model_validator(mode="before")
    @classmethod
    def discard_legacy_scores(cls, data: Any) -> Any:
        # Older plans and journal entries included a copy of the actor's score.
        if isinstance(data, dict) and ("balance" in data or "value" in data):
            return {k: v for k, v in data.items() if k not in ("balance", "value")}
        return data

    def evidence(self) -> Facts:
        return self.model_dump(include={"present", "wanted", "choice"})


class Feedback(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    decision: Appraisal
    observed: dict[str, JsonValue]
    teacher: Literal["observation", "oracle"] = "observation"
    reward: Grade | None = None


# An independent teacher can inspect the completed trial. No future result or
# privileged label is supplied to the pre-dispatch question.
Oracle = Callable[[Facts, Facts, Facts, Facts], bool | None]


class JudgmentHistory:
    """Adapt semantic facts and ordered receipts to Cliste's internal critic."""

    def __init__(
        self,
        memory: ExperienceCoordinator,
        *,
        seed: int = 0,
        oracle: Oracle | None = None,
        frozen: bool = False,
    ) -> None:
        self.memory = memory
        self._critic_seed = seed + 647
        if frozen and oracle is not None:
            raise ValueError("disconnect the oracle for frozen evaluation")
        self._oracle = oracle
        self._frozen = frozen

    def _history(self, evidence: Facts) -> Iterable[tuple[Reply, Grade | None]]:
        cue = content_cue({"assessment": evidence}, WIDTH)[None]
        for answer in sorted(self.memory.recall(cue), key=lambda a: a.receipt.sequence):
            event = answer.experience
            if (
                event.kind != ExperienceKind.OBSERVATION
                or event.role != "action_feedback"
                or event.source != "sophia"
            ):
                continue
            try:
                prior = Feedback.model_validate_json(event.content_json)
            except ValidationError:
                continue
            if canonical_json(prior.decision.evidence()) != canonical_json(evidence):
                continue
            reward = prior.reward
            if "reward" not in prior.model_fields_set:
                # Earlier receipts retained only the committed reply and outcome.
                reward = grade(
                    prior.decision.reply, matches(prior.observed, prior.decision.wanted)
                )
            yield prior.decision.reply, reward

    @staticmethod
    def _evidence(present: Facts, wanted: Facts, choice: Facts) -> Facts:
        return {
            "present": material(present),
            "wanted": material(wanted),
            "choice": material(choice),
        }

    def action_value(self, present: Facts, wanted: Facts, choice: Facts) -> int:
        """Rank from followed actions without asking for a new judgment."""
        value = 0
        for reply, _ in self._history(self._evidence(present, wanted, choice)):
            value = practice(value, reply)
        return value

    def judge(self, present: Facts, wanted: Facts, choice: Facts) -> Appraisal:
        evidence = self._evidence(present, wanted, choice)
        states = [content_cue({role: state}, WIDTH) for role, state in evidence.items()]
        advice = appraise(states, self._history(evidence), seed=self._critic_seed)
        return Appraisal(**evidence, reply=advice.reply)

    def review(
        self, decision: Appraisal, observed: Facts, *, execution_id: str
    ) -> None:
        """Grade only the decision in force when the command was attempted."""
        if self._frozen:
            return
        evidence = decision.evidence()
        result = material(observed)
        if self._oracle is None:
            # A sensor can omit a required fact. Absence leaves credit open.
            attained = (
                matches(result, decision.wanted)
                if result.keys() >= decision.wanted.keys()
                else None
            )
        else:
            attained = self._oracle(
                evidence["present"],
                evidence["wanted"],
                evidence["choice"],
                result.copy(),
            )
        feedback = Feedback(
            decision=decision,
            observed=result,
            teacher="oracle" if self._oracle is not None else "observation",
            reward=grade(decision.reply, attained) if attained is not None else None,
        )
        event = Experience(
            life_id=self.memory.life_id,
            event_id=uuid4().hex,
            conversation_id=execution_id,
            request_id=execution_id,
            kind=ExperienceKind.OBSERVATION,
            source="sophia",
            role="action_feedback",
            occurred_at=datetime.now(timezone.utc),
            content_json=feedback.model_dump_json(),
        )
        self.memory.admit(event, content_cue({"assessment": evidence}, WIDTH)[None])
