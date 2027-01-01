"""Replay contextual forecasts from decision-time history on explicit request."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from datetime import datetime
from itertools import islice
import json
from typing import Literal

from cliste.core.credit import Reply, practice
from logos_config import Neo4jConfig, get_env_value
from neo4j import GraphDatabase
from pydantic import ValidationError

from sophia.cognition.experience import ExperienceKind, canonical_json
from sophia.cognition.experience_store import (
    CorruptExperienceStore,
    Neo4jExperienceStore,
)
from sophia.cognition.goal_evaluation import Appraisal, Feedback, Shadow
from sophia.cognition.inspection import committed_experience
from sophia.cognition.reliability import forecast
from sophia.forecast_models import MAX_REVIEWS, ForecastReview


@dataclass(frozen=True, slots=True)
class _Prior:
    sequence: int
    reply: Reply
    outcome: bool | None
    actor_value: int


class Replay:
    """Read verified feedback once, oldest first, within one life."""

    def __init__(self) -> None:
        self._contexts: dict[str, list[_Prior]] = {}

    @staticmethod
    def _estimate(
        decision: Appraisal, history: list[_Prior], sequence: int
    ) -> Shadow | None:
        ref = decision.feedback_ref
        if ref is None:
            return decision.shadow
        # The actor may have seen only a prefix when judgments overlap.
        # Decline to score if that prefix cannot be recovered exactly.
        if (
            decision.shadow is not None
            or ref.sequence >= sequence
            or ref.count > len(history)
            or ref.sequence != (history[ref.count - 1].sequence if ref.count else 0)
        ):
            return None
        value = history[ref.count - 1].actor_value if ref.count else 0
        return Shadow(
            actor_positive=value > 0 if value else None,
            forecast=forecast(
                decision.reply,
                ((p.reply, p.outcome) for p in islice(history, ref.count)),
            ),
        )

    def add(
        self, sequence: int, feedback: Feedback, *, score: bool = True
    ) -> Shadow | None:
        decision = feedback.decision
        history = self._contexts.setdefault(canonical_json(decision.evidence()), [])
        estimate = (
            self._estimate(decision, history, sequence)
            if score and feedback.teacher == "observation"
            else None
        )
        # Even an ungraded or oracle-reviewed reply affected the actor. Only
        # complete, independent observations can teach the estimator.
        value = practice(history[-1].actor_value if history else 0, decision.reply)
        history.append(
            _Prior(sequence, decision.reply, feedback.observed_outcome(), value)
        )
        return estimate


@dataclass
class Comparison:
    """Only compare decisions for which both sides supplied a direction."""

    paired: int = 0
    both_correct: int = 0
    both_wrong: int = 0
    shadow_only_correct: int = 0
    other_only_correct: int = 0

    def add(self, shadow: bool, other: bool | None, actual: bool) -> None:
        if other is None:
            return
        self.paired += 1
        if shadow == other == actual:
            self.both_correct += 1
        elif shadow == other:
            self.both_wrong += 1
        elif shadow == actual:
            self.shadow_only_correct += 1
        else:
            self.other_only_correct += 1


def _majority(hits: int, total: int) -> bool | None:
    return None if hits * 2 == total else hits * 2 > total


def _review(
    sequence: int, occurred_at: datetime, feedback: Feedback, shadow: Shadow | None
) -> ForecastReview:
    """Project one row for both the CLI summary and the interactive viewer."""
    decision = feedback.decision
    kind: Literal["action", "adoption"] = (
        "adoption" if "wanted" in decision.choice else "action"
    )
    actual = feedback.observed_outcome()
    if shadow is None:
        return ForecastReview(
            sequence=sequence,
            occurred_at=occurred_at,
            kind=kind,
            source="none",
            critic_positive=decision.reply == 1,
            actual=actual,
            status=(
                "oracle"
                if feedback.teacher == "oracle"
                else (
                    "without_shadow"
                    if decision.feedback_ref is None
                    else "history_mismatch"
                )
            ),
        )
    estimate = shadow.forecast
    prediction = estimate.prediction
    return ForecastReview(
        sequence=sequence,
        occurred_at=occurred_at,
        kind=kind,
        source="recorded" if decision.feedback_ref is None else "replayed",
        status=(
            "unresolved"
            if actual is None
            else (
                "abstained"
                if prediction is None
                else "correct" if prediction == actual else "wrong"
            )
        ),
        actual=actual,
        prediction=prediction,
        probability=estimate.probability,
        support=estimate.support,
        critic_positive=decision.reply == 1,
        actor_positive=shadow.actor_positive,
        same_signal_positive=_majority(estimate.hits, estimate.support),
        context_positive=_majority(estimate.positive, estimate.resolved),
    )


@dataclass
class Scores:
    reviewed: int = 0
    oracle: int = 0
    recorded: int = 0
    replayed: int = 0
    history_mismatch: int = 0
    without_shadow: int = 0
    unresolved: int = 0
    abstained: int = 0
    correct: int = 0
    wrong: int = 0
    critic: Comparison = field(default_factory=Comparison)
    actor_sign: Comparison = field(default_factory=Comparison)
    same_signal_counts: Comparison = field(default_factory=Comparison)
    context_counts: Comparison = field(default_factory=Comparison)

    def add(self, row: ForecastReview) -> None:
        self.reviewed += 1
        if row.source == "recorded":
            self.recorded += 1
        elif row.source == "replayed":
            self.replayed += 1
        setattr(self, row.status, getattr(self, row.status) + 1)
        if row.prediction is None or row.actual is None:
            return
        self.critic.add(row.prediction, row.critic_positive, row.actual)
        self.actor_sign.add(row.prediction, row.actor_positive, row.actual)
        self.same_signal_counts.add(
            row.prediction, row.same_signal_positive, row.actual
        )
        self.context_counts.add(row.prediction, row.context_positive, row.actual)


class UnknownLife(ValueError):
    """The requested life has no retained journal."""


class ReportRangeError(ValueError):
    """The requested review interval is reversed or too large."""


def report(
    store: Neo4jExperienceStore,
    life_id: str,
    *,
    start_sequence: int = 1,
    end_sequence: int | None = None,
    reviews: list[ForecastReview] | None = None,
) -> dict[str, object]:
    """Page one life at a fixed upper sequence. Only the viewer retains review rows."""
    if start_sequence < 1 or (
        end_sequence is not None and start_sequence > end_sequence
    ):
        raise ReportRangeError("invalid forecast range")
    actions, adoptions = Scores(), Scores()
    replay = Replay()
    after = pending = 0
    upper = None
    while True:
        page = store.inspect_page(
            life_id,
            roles=("action_feedback",),
            include_payload=True,
            after_sequence=after,
            high_watermark=upper,
        )
        if page is None:
            raise UnknownLife("unknown memory life")
        upper = page.high_watermark
        for entry in page.records:
            if end_sequence is not None and entry.sequence > end_sequence:
                break
            selected = entry.sequence >= start_sequence
            if entry.receipt is None:
                pending += int(selected)
                continue
            event = committed_experience(life_id, entry)
            if (
                event.role != "action_feedback"
                or event.kind != ExperienceKind.OBSERVATION
                or event.source != "sophia"
            ):
                continue
            try:
                feedback = Feedback.model_validate_json(event.content_json)
            except ValidationError:
                raise CorruptExperienceStore("invalid action feedback") from None
            shadow = replay.add(entry.sequence, feedback, score=selected)
            if not selected:
                continue
            row = _review(entry.sequence, event.occurred_at, feedback, shadow)
            if reviews is not None:
                if len(reviews) >= MAX_REVIEWS:
                    raise ReportRangeError("narrow the forecast range")
                reviews.append(row)
            group = adoptions if row.kind == "adoption" else actions
            group.add(row)
        if page.next_sequence is None or (
            end_sequence is not None and page.next_sequence >= end_sequence
        ):
            break
        after = page.next_sequence
    return {
        "high_watermark": upper,
        "pending_rows": pending,
        "actions": asdict(actions),
        "adoptions": asdict(adoptions),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--life-id", required=True)
    parser.add_argument("--database", default="neo4j")
    args = parser.parse_args()
    config = Neo4jConfig()  # type: ignore[call-arg]  # NEO4J_PASSWORD
    with GraphDatabase.driver(
        get_env_value("NEO4J_URI") or config.uri, auth=(config.user, config.password)
    ) as driver:
        store = Neo4jExperienceStore(driver, args.database)
        print(json.dumps(report(store, args.life_id), indent=2))


if __name__ == "__main__":
    main()
