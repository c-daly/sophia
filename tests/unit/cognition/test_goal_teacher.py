"""An instrument owns its answer key. Only committed advice can be graded."""

from collections import Counter

import pytest

from sophia.cognition.experience import EncodedExperience
from sophia.cognition.goal_recall import GoalRecall
from tests.unit.cognition.test_goal_recall import life, teach, ask  # noqa: F401

pytestmark = pytest.mark.unit


def receipts(planner):
    for entry in planner.memory._memory._store.entries:
        event = EncodedExperience.from_bytes(entry.payload).experience
        if event.role == "action_feedback":
            yield event.content


def test_oracle_corrects_only_committed_predictions_then_leaves(life):  # noqa: F811
    # Both buttons light the panel. The independent circuit sensor sees which
    # switch actually powers the lamp. Planner-visible results stay identical.
    answers = {"press": True, "turn": False}
    calls = []

    def oracle(present, wanted, choice, observed):
        assert present == {"phase": "off"}
        assert wanted == {"phase": "lit"}
        assert observed == {"phase": "lit"}
        calls.append(choice["action"])
        return answers[choice["action"]]

    trainer = GoalRecall(life.memory, seed=7, oracle=oracle)
    for command in answers:
        teach(trainer, "off", command, "lit")
    first = ask(trainer)
    assert first and not calls and not list(receipts(trainer))
    # Exercise *both* options with independent forced dispatches. The grader
    # sees no prediction, and the critic never sees the hidden circuit.
    for verb in reversed(answers):
        route = trainer.plan(
            {"phase": "off"}, {"phase": "lit"}, allowed=lambda e: e.action == verb
        )
        assert route
        step = route.steps[0]
        assert set(step.action.choice) == {"action", "participant"}
        assert len(calls) == len(list(receipts(trainer)))
        trainer.observe(
            step.effect,
            decision=step.model_dump(mode="json"),
            execution_id=verb,
            source="instrument",
        )
    assert Counter(calls) == Counter(answers.keys())
    reports = list(receipts(trainer))
    assert len(reports) == 2
    for report in reports:
        choice = report["decision"]
        assert report["teacher"] == "oracle"
        success = answers[choice["choice"]["action"]]
        assert report["reward"] == (1 if (choice["reply"] == 1) == success else -1)

    # Only the assessment remains in operation. Force each option separately
    # to measure the held predictions before evaluating an actual free choice.
    frozen = GoalRecall(life.memory, seed=7, frozen=True)
    for verb in answers:
        step = frozen.plan(
            {"phase": "off"}, {"phase": "lit"}, allowed=lambda e: e.action == verb
        ).steps[0]
        assert (step.action.reply == 1) == answers[verb]
        assert frozen.critic.action_value(**step.action.evidence()) == next(
            r["decision"]["reply"]
            for r in reports
            if r["decision"]["choice"]["action"] == verb
        )
    # Exploration commits each corrected reply once. The original judgments
    # already paid the actor before the oracle could correct them.
    for verb in answers:
        route = trainer.plan(
            {"phase": "off"}, {"phase": "lit"}, allowed=lambda e: e.action == verb
        )
        command = route.steps[0]
        trainer.observe(
            command.effect,
            decision=command.model_dump(mode="json"),
            execution_id="follow",
            source="instrument",
        )
    reports = list(receipts(trainer))
    assert len(reports) == len(calls) == 4
    selected = ask(frozen).steps[0]
    assert selected.effect.action == "press"
    frozen.observe(
        selected.effect,
        decision=selected.model_dump(mode="json"),
        execution_id="blind",
        source="instrument",
    )
    assert list(receipts(frozen)) == reports and len(calls) == 4
    # Ordinary life can correct that judgment through later visible evidence.
    live = GoalRecall(life.memory, seed=7)
    for i in range(3):
        chosen = live.plan(
            {"phase": "off"}, {"phase": "lit"}, allowed=lambda e: e.action == "turn"
        ).steps[0]
        live.observe(
            chosen.effect,
            decision=chosen.model_dump(mode="json"),
            execution_id=str(i),
            source="sensor",
        )
    assert (
        live.critic.judge(
            chosen.action.present, chosen.action.wanted, chosen.action.choice
        ).reply
        == 1
    )
    assert len(calls) == 4


def test_grade_parent_when_it_finishes_even_if_intermediate_was_successful(
    life,  # noqa: F811
):
    observations = []

    def oracle(here, goal, choice, result):
        observations.append((goal["phase"], choice, result["phase"]))
        return goal == result

    trainer = GoalRecall(life.memory, oracle=oracle)
    teach(trainer, "off", "enter", "ready")
    teach(trainer, "ready", "switch", "lit")
    child, parent = ask(trainer).steps
    trainer.observe(
        child.effect,
        decision=child.model_dump(mode="json"),
        execution_id="run",
        source="sensor",
    )
    assert len(observations) == 1
    assert observations[0][0] == "ready"
    assert observations[0][1]["action"] == "enter"
    assert observations[0][2] == "ready"
    trainer.observe(
        parent.effect.model_copy(update={"after": child.effect.after}),
        succeeded=False,
        adoptions=(parent.adoption,),
        decision=parent.model_dump(mode="json"),
        execution_id="run",
        source="sensor",
    )
    assert len(observations) == 3
    assert observations[1][1]["action"] == "switch"
    assert observations[2] == ("lit", {"wanted": {"phase": "ready"}}, "ready")
    assert ask(trainer).steps[0].action.reply == 1
    assert ask(trainer).steps[-1].adoption.reply == -10


def test_no_grade_for_unknown_outcome_or_a_rejected_proposal(life):  # noqa: F811
    for command in ("turn", "press"):
        teach(life, "off", command, "lit")
    unknown = GoalRecall(life.memory, oracle=lambda *_: None)
    route = ask(unknown)
    choice = route.steps[0]
    unknown.observe(
        choice.effect,
        decision=choice.model_dump(mode="json"),
        execution_id="unresolved",
        source="sensor",
    )
    (report,) = list(receipts(unknown))
    assert report["reward"] is None
    later = unknown.critic.judge(
        choice.action.present, choice.action.wanted, choice.action.choice
    )
    assert later.reply == choice.action.reply
    assert unknown.critic.action_value(**later.evidence()) == choice.action.reply
