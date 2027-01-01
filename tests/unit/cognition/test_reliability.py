"""Check blind forecasts, chronology and the separation of prediction from choice."""

import pytest

from sophia.cognition.continuing_memory import ContinuingMemory
from sophia.cognition.experience import WIDTH, EncodedExperience, ExperienceEncoder
from sophia.cognition.experience_content import content_cue
from sophia.cognition.goal_evaluation import (
    Appraisal,
    Feedback,
    FeedbackRef,
    JudgmentHistory,
)
from sophia.cognition.goal_recall import GoalRecall
from sophia.cognition.reliability import forecast
from sophia.cognition.reliability_report import Replay
from tests.unit.cognition.test_continuing_memory import JournalDouble, coordinator
from tests.unit.cognition.test_goal_recall import ask, teach, life  # noqa: F401
from tests.unit.cognition.test_goal_teacher import receipts

pytestmark = pytest.mark.unit


def replay(journal, next_decision):
    reader = Replay()
    for row in journal.entries:
        event = EncodedExperience.from_bytes(row.payload).experience
        if event.role == "action_feedback":
            yield reader.add(
                row.sequence, Feedback.model_validate_json(event.content_json)
            )
    # Supply no outcome for the new decision.
    yield reader.add(
        journal.entries[-1].sequence + 1, Feedback(decision=next_decision, observed={})
    )


def test_outcome_depends_on_signal_in_both_directions():
    rows = [("green", False), ("red", True), ("red", None)] * 4
    green, red = (forecast(signal, rows) for signal in ("green", "red"))
    assert green.prediction is False and red.prediction is True
    assert (red.resolved, red.positive, red.support, red.hits) == (8, 4, 4, 4)
    assert red.probability == pytest.approx(1 - green.probability)
    assert forecast("new", rows).prediction is None
    assert forecast("red", [("red", None)]).probability is None
    assert forecast("red", [("red", True), ("red", False), ("red", None)]) == forecast(
        "red", [("red", True), ("red", False)]
    )


def test_same_counts_different_chronology_and_exact_tie():
    rows = [(1, True)] * 4 + [(1, False)] * 2
    forward = forecast(1, rows)
    backward = forecast(1, reversed(rows))
    assert forward.hits == backward.hits == 4
    assert forward.prediction is False and backward.prediction is True
    # Check the abstention boundary independently of the weighting rule.
    assert forward.model_copy(update={"probability": 0.5}).prediction is None


def test_intervening_feedback_cannot_revise_a_commitment(life):  # noqa: F811
    teach(life, "off", "press", "lit")
    first = ask(life).steps[0]
    assert first.action.feedback_ref == FeedbackRef(sequence=0, count=0)
    assert set(first.action.evidence()) == {"present", "wanted", "choice"}
    committed = first.model_dump(mode="json")
    assert "shadow" not in committed["action"]
    life.critic.review(first.action, {"phase": "lit"}, execution_id="other")
    life.observe(
        first.effect.model_copy(update={"after": {"phase": "off"}}),
        decision=committed,
        execution_id="original",
        source="sensor",
        succeeded=False,
    )
    first_review, second_review = receipts(life)
    assert first_review["decision"] == second_review["decision"] == committed["action"]
    assert first_review["observed"] != second_review["observed"]
    later = ask(life).steps[0].action
    original, overlapping, latest = replay(life.memory._memory._store, later)
    assert original == overlapping
    assert original.forecast.prediction is None
    assert original.actor_positive is None
    assert latest.forecast.resolved == 2
    assert latest.forecast.prediction is False
    assert latest.forecast.hits == 1


def test_live_feedback_preserves_encoded_facts(life, monkeypatch):  # noqa: F811
    def unexpected(*args, **kwargs):
        pytest.fail("forecast work during judgment or review")

    monkeypatch.setattr(Feedback, "observed_outcome", unexpected)
    context = ({"a": 0}, {"b": True}, {"do": "x"})
    for i in range(2):
        decision = life.critic.judge(*context)
        assert decision.shadow is None
        life.critic.review(decision, {"b": True}, execution_id=str(i))
    encoded = EncodedExperience.from_bytes(
        life.memory._memory._store.entries[-1].payload
    )
    event = encoded.experience
    saved = Feedback.model_validate_json(event.content_json)
    assert saved.decision.feedback_ref == FeedbackRef(sequence=1, count=1)
    original = event.model_copy(
        update={
            "content_json": saved.model_dump_json(
                exclude={"decision": {"feedback_ref"}}
            )
        }
    )
    cues = content_cue({"assessment": decision.evidence()}, WIDTH)[None]
    baseline = ExperienceEncoder().encode(original, cues)
    assert encoded.material == baseline.material
    assert encoded.cues == baseline.cues


def test_prior_receipts_predict_against_the_critic_without_changing_its_reply():
    journal = JournalDouble()
    memory = ContinuingMemory(journal, "test-life")
    context = dict(
        present={"stage": "before"}, wanted={"ok": True}, choice={"op": "try"}
    )
    try:
        actor = JudgmentHistory(coordinator(memory))
        # Negative replies paired with successes give the critic a positive
        # balance. The positive reply has nevertheless preceded failure twice.
        for i, (signal, result) in enumerate([(-10, True)] * 3 + [(1, False)] * 2):
            actor.review(
                Appraisal(**context, reply=signal), {"ok": result}, execution_id=str(i)
            )
        before = actor.judge(**context)
        *missing, estimate = replay(journal, before)
        assert missing == [None] * 5
        assert before.reply == 1 and estimate.forecast.prediction is False
        assert estimate.actor_positive is False
        assert actor.action_value(**context) == -8
        assert estimate.forecast.support == 2
        assert estimate.forecast.positive == 3
        assert estimate.forecast.resolved == 5
        for name, new in (
            ("present", {"stage": "different"}),
            ("wanted", {"ok": False}),
            ("choice", {"op": "other"}),
        ):
            assert actor.judge(**{**context, name: new}).feedback_ref.count == 0
        assert len(journal.entries) == 5
    finally:
        memory.close()
    reopened = ContinuingMemory(journal, "test-life")
    try:
        restored = JudgmentHistory(coordinator(reopened))
        assert restored.judge(**context) == before
        assert restored.action_value(**context) == -8
    finally:
        reopened.close()


def test_no_grade_or_oracle_leak_and_only_one_recall(life, monkeypatch):  # noqa: F811
    context = dict(present={"a": 0}, wanted={"b": True}, choice={"do": "x"})
    teacher = JudgmentHistory(life.memory, oracle=lambda *_: True)
    teacher.review(teacher.judge(**context), {"b": True}, execution_id="hidden")
    life.critic.review(
        life.critic.judge(**context), {"other": True}, execution_id="partial"
    )
    seen = []
    recall = life.memory.recall

    def permute(cue):
        seen.append(cue)
        return tuple(reversed(recall(cue)))

    monkeypatch.setattr(life.memory, "recall", permute)
    decision = life.critic.judge(**context)
    assert len(seen) == 1
    assert decision.feedback_ref == FeedbackRef(sequence=2, count=2)
    _, _, estimate = replay(life.memory._memory._store, decision)
    assert estimate.forecast.resolved == 0
    assert estimate.forecast.prediction is None
    assert estimate.actor_positive == (life.critic.action_value(**context) > 0)
    assert (
        Feedback(
            decision=decision, observed={"b": True}, reward=None
        ).observed_outcome()
        is None
    )
    # Older ungraded formats can be resolved from complete observations alone.
    assert Feedback(decision=decision, observed={"b": True}).observed_outcome() is True
    assert Feedback(decision=decision, observed={"b": 1}).observed_outcome() is False
    assert (
        Feedback(decision=decision, observed={"other": True}).observed_outcome() is None
    )


def test_shadow_is_not_an_input_to_actor_or_critic(life):  # noqa: F811
    teach(life, "off", "press", "lit")
    step = ask(life).steps[0]
    stored = step.model_dump(mode="json")
    stored["action"].pop("feedback_ref")
    stored["action"]["shadow"] = dict(
        actor_positive=False,
        forecast=dict(probability=0.0, resolved=99, positive=0, support=99, hits=0),
    )
    life.observe(step.effect, execution_id="tried", source="sensor", decision=stored)
    later = ask(life)
    assert later.utility == step.action.reply
    assert later.steps[0].action.reply == 1
    legacy, latest = replay(life.memory._memory._store, later.steps[0].action)
    assert legacy.forecast.resolved == 99
    assert latest.forecast.resolved == 1
    assert latest.forecast.positive == 1
    assert len(list(receipts(life))) == 1
    frozen = GoalRecall(life.memory, frozen=True)
    frozen.critic.review(step.action, {"phase": "off"}, execution_id="frozen")
    assert len(list(receipts(life))) == 1
