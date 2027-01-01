"""Check blind forecasts, chronology and the separation of prediction from choice."""

import pytest

from sophia.cognition.continuing_memory import ContinuingMemory
from sophia.cognition.goal_evaluation import Appraisal, Feedback, JudgmentHistory
from sophia.cognition.goal_recall import GoalRecall
from sophia.cognition.reliability import forecast
from tests.unit.cognition.test_continuing_memory import JournalDouble, coordinator
from tests.unit.cognition.test_goal_recall import ask, teach, life  # noqa: F401
from tests.unit.cognition.test_goal_teacher import receipts

pytestmark = pytest.mark.unit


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
    assert first.action.shadow.forecast.prediction is None
    assert first.action.shadow.actor_positive is None
    assert set(first.action.evidence()) == {"present", "wanted", "choice"}
    committed = first.model_dump(mode="json")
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
    assert later.shadow.forecast.resolved == 2
    assert later.shadow.forecast.prediction is False
    assert later.shadow.forecast.hits == 1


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
        assert before.reply == 1 and before.shadow.forecast.prediction is False
        assert before.shadow.actor_positive is False
        assert actor.action_value(**context) == -8
        assert before.shadow.forecast.support == 2
        assert before.shadow.forecast.positive == 3
        assert before.shadow.forecast.resolved == 5
        for name, new in (
            ("present", {"stage": "different"}),
            ("wanted", {"ok": False}),
            ("choice", {"op": "other"}),
        ):
            assert actor.judge(**{**context, name: new}).shadow.forecast.resolved == 0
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
    assert decision.shadow.forecast.resolved == 0
    assert decision.shadow.forecast.prediction is None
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
    stored["action"]["shadow"]["actor_positive"] = False
    stored["action"]["shadow"]["forecast"].update(
        probability=0.0, resolved=99, positive=0, support=99, hits=0
    )
    life.observe(step.effect, execution_id="tried", source="sensor", decision=stored)
    later = ask(life)
    assert later.utility == step.action.reply
    assert later.steps[0].action.reply == 1
    assert later.steps[0].action.shadow.forecast.resolved == 1
    assert later.steps[0].action.shadow.forecast.positive == 1
    assert len(list(receipts(life))) == 1
    frozen = GoalRecall(life.memory, frozen=True)
    frozen.critic.review(step.action, {"phase": "off"}, execution_id="frozen")
    assert len(list(receipts(life))) == 1
