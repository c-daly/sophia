"""Compare committed forecasts on followed decisions, without rerunning a learner."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json

from logos_config import Neo4jConfig, get_env_value
from neo4j import GraphDatabase
from pydantic import ValidationError

from sophia.cognition.experience import ExperienceKind
from sophia.cognition.experience_store import (
    CorruptExperienceStore,
    Neo4jExperienceStore,
)
from sophia.cognition.goal_evaluation import Feedback
from sophia.cognition.inspection import committed_experience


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


@dataclass
class Scores:
    reviewed: int = 0
    oracle: int = 0
    without_shadow: int = 0
    unresolved: int = 0
    abstained: int = 0
    correct: int = 0
    wrong: int = 0
    critic: Comparison = field(default_factory=Comparison)
    actor_sign: Comparison = field(default_factory=Comparison)
    same_signal_counts: Comparison = field(default_factory=Comparison)
    context_counts: Comparison = field(default_factory=Comparison)

    def add(self, feedback: Feedback) -> None:
        self.reviewed += 1
        if feedback.teacher == "oracle":
            self.oracle += 1
            return
        decision = feedback.decision
        shadow = decision.shadow
        if shadow is None:
            self.without_shadow += 1
            return
        actual = feedback.observed_outcome()
        if actual is None:
            self.unresolved += 1
            return
        estimate = shadow.forecast
        prediction = estimate.prediction
        if prediction is None:
            self.abstained += 1
            return
        if prediction == actual:
            self.correct += 1
        else:
            self.wrong += 1
        self.critic.add(prediction, decision.reply == 1, actual)
        self.actor_sign.add(prediction, shadow.actor_positive, actual)
        self.same_signal_counts.add(
            prediction, _majority(estimate.hits, estimate.support), actual
        )
        self.context_counts.add(
            prediction, _majority(estimate.positive, estimate.resolved), actual
        )


def report(store: Neo4jExperienceStore, life_id: str) -> dict[str, object]:
    """Page one life at a fixed upper sequence. Never print raw observations."""
    actions, adoptions = Scores(), Scores()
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
            raise ValueError("unknown memory life")
        upper = page.high_watermark
        for entry in page.records:
            if entry.receipt is None:
                pending += 1
                continue
            event = committed_experience(life_id, entry)
            if (
                event.role != "action_feedback"
                or event.kind != ExperienceKind.OBSERVATION
                or event.source != "sophia"
            ):
                continue
            try:
                review = Feedback.model_validate_json(event.content_json)
            except ValidationError:
                raise CorruptExperienceStore("invalid action feedback") from None
            group = adoptions if "wanted" in review.decision.choice else actions
            group.add(review)
        if page.next_sequence is None:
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
