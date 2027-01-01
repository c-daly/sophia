"""Evaluate a proposed action or subgoal in the context of its active goal."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from cliste.core.credit import Grade, Reply, appraise, grade, practice
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    ValidationError,
    model_validator,
)

from sophia.cognition.experience import (
    WIDTH,
    Experience,
    ExperienceKind,
    canonical_json,
)
from sophia.cognition.experience_content import content_cue, separate
from sophia.cognition.experience_service import ExperienceCoordinator
from sophia.cognition.reliability import Forecast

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


class FeedbackRef(BaseModel):
    """Last matching receipt and count at judgment, detached from encoded facts."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    sequence: int = Field(ge=0)
    count: int = Field(ge=0)


class Shadow(BaseModel):
    """Version 1 diagnostic, still readable on historical decisions."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    version: Literal[1] = 1
    actor_positive: bool | None
    forecast: Forecast


class Appraisal(BaseModel):
    """The judgment is committed before dispatch, without access to the outcome."""

    model_config = ConfigDict(extra="forbid", strict=True)
    present: dict[str, JsonValue]
    wanted: dict[str, JsonValue]
    choice: dict[str, JsonValue]
    reply: Reply
    feedback_ref: FeedbackRef | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    shadow: Shadow | None = Field(default=None, exclude_if=lambda v: v is None)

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

    def observed_outcome(self) -> bool | None:
        """Only a complete observation can resolve the shadow's proposition."""
        if self.teacher != "observation" or (
            self.reward is None and "reward" in self.model_fields_set
        ):
            return None
        wanted = self.decision.wanted
        if not wanted or not self.observed.keys() >= wanted.keys():
            return None
        return matches(self.observed, wanted)

    def credit(self) -> tuple[Reply, Grade | None]:
        """Keep the existing critic's interpretation of historical receipts."""
        reply = self.decision.reply
        if "reward" not in self.model_fields_set:
            return reply, grade(reply, matches(self.observed, self.decision.wanted))
        return reply, self.reward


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

    def _history(self, evidence: Facts) -> Iterable[tuple[int, Feedback]]:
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
            yield answer.receipt.sequence, prior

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
        for _, prior in self._history(self._evidence(present, wanted, choice)):
            value = practice(value, prior.decision.reply)
        return value

    def judge(self, present: Facts, wanted: Facts, choice: Facts) -> Appraisal:
        evidence = self._evidence(present, wanted, choice)
        states = [content_cue({role: state}, WIDTH) for role, state in evidence.items()]
        history = list(self._history(evidence))
        advice = appraise(
            states, (p.credit() for _, p in history), seed=self._critic_seed
        )
        # Other decisions may be reviewed before this one. Keep the boundary
        # of the recall actually used, without a second query or a forecast.
        return Appraisal(
            **evidence,
            reply=advice.reply,
            feedback_ref=FeedbackRef(
                sequence=history[-1][0] if history else 0, count=len(history)
            ),
        )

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
