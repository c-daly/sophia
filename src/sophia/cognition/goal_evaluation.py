"""Evaluate a proposed action or subgoal in the context of its active goal."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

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
    reply: Literal[1, -10]
    balance: int

    @property
    def utility(self) -> int:
        # Unseen choices have no learned preference.
        return self.reply if self.balance else 0


class Feedback(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    decision: Appraisal
    observed: dict[str, JsonValue]


class ActionCritic:
    """Cliste's local-credit rule, recovering prior judgments from the same life.

    Reinforce an accurate judgment and correct an inaccurate one. Cold alternatives
    tie until there is evidence. Only followed advice receives feedback.
    """

    def __init__(self, memory: ExperienceCoordinator) -> None:
        self.memory = memory

    def judge(self, present: Facts, wanted: Facts, choice: Facts) -> Appraisal:
        evidence: Facts = {
            "present": material(present),
            "wanted": material(wanted),
            "choice": material(choice),
        }
        cue = content_cue({"assessment": evidence}, WIDTH)[None]
        balance = 0
        for answer in self.memory.recall(cue):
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
            vote = prior.decision
            if canonical_json(vote.model_dump(include=set(evidence))) != canonical_json(
                evidence
            ):
                continue
            attained = matches(prior.observed, vote.wanted)
            reward = 1 if (vote.reply > 0) == attained else -1
            balance += reward if vote.reply > 0 else -reward
        return Appraisal.model_validate(
            {**evidence, "reply": 1 if balance >= 0 else -10, "balance": balance}
        )

    def review(
        self, decision: Appraisal, observed: Facts, *, execution_id: str
    ) -> None:
        """Admit measured evidence. The reply itself cannot establish success."""
        feedback = Feedback(decision=decision, observed=material(observed))
        evidence = decision.model_dump(exclude={"reply", "balance"})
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
