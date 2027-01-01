"""Control the evidence, alternatives, and local versus parent outcomes."""

import pytest

from sophia.cognition.continuing_memory import ContinuingMemory
from sophia.cognition.experience import EncodedExperience
from sophia.cognition.goal_recall import Effect, GoalRecall
from sophia.knowledge_graph.graph import KnowledgeGraph
from sophia.knowledge_graph.node import Node
from sophia.planner import Planner
from tests.unit.cognition.test_continuing_memory import JournalDouble, coordinator

pytestmark = pytest.mark.unit


@pytest.fixture
def life():
    memory = ContinuingMemory(JournalDouble(), "test-life")
    try:
        yield GoalRecall(coordinator(memory))
    finally:
        memory.close()


def teach(life, start, command, end):
    life.record(
        Effect(
            before={"phase": start},
            action=command,
            participant="lamp",
            after={"phase": end},
        ),
        execution_id="demo",
        source="sensor",
    )


def ask(life, **kwargs):
    return life.plan(
        {"phase": "off", "request_id": "private"},
        {"phase": "lit"},
        allowed=lambda effect: True,
        **kwargs,
    )


def test_unrelated_graph_grounds_recalled_commands_only_when_unambiguous(life):
    kg = KnowledgeGraph()
    planner = Planner(kg, experience=life)
    planner.update_state({"phase": "off"})
    goal = {"target_state": {"phase": "lit"}}

    def register(verb, handle):
        kg.add_node(
            Node(
                uuid=handle,
                name=verb,
                type="action",
                properties={
                    "action_type": verb,
                    "participant": "lamp",
                    "target": "unit_34",
                },
            )
        )

    register("switch", "a")
    register("connect", "b")
    assert not planner.plan(goal)
    teach(life, "ready", "switch", "lit")
    assert not planner.plan(goal)
    teach(life, "off", "connect", "ready")
    assert [step["id"] for step in planner.plan(goal)] == ["b", "a"]
    register("connect", "other")
    assert not planner.plan(goal)


def test_feedback_changes_which_subgoal_is_asked_first_and_survives_replay(life):
    # Supply two equally witnessed routes of the same length. Whichever route
    # recall prefers initially, let the child succeed and the parent fail.
    for middle in ("ready", "standby"):
        teach(life, "off", "enter", middle)
        teach(life, middle, "switch", "lit")
    original = ask(life)
    assert original and len(original.steps) == 2
    child, last = original.steps
    assert child.adoption is None and last.adoption is not None
    assert original.utility == 0
    assert ask(life) == original
    life.critic.review(child.action, child.effect.after, execution_id="run")
    assert (
        life.critic.judge(
            child.action.present, child.action.wanted, child.action.choice
        ).reply
        == 1
    )
    assert (
        life.critic.action_value(
            last.adoption.present, last.adoption.wanted, last.adoption.choice
        )
        == 0
    )
    life.critic.review(last.adoption, child.effect.after, execution_id="run")
    # A mistaken endorsement paid the actor +1 even though the oracle corrected
    # the critic. Expose that same choice to the corrected reply on its next use.
    if last.adoption.reply == 1:
        retry = ask(life)
        assert retry and retry.steps[-1].adoption.reply == -10
        life.critic.review(
            retry.steps[-1].adoption, child.effect.after, execution_id="retry"
        )

    # The second judgment changes the query itself, even with room for only
    # one prerequisite. The primitive that reached the first one keeps credit.
    def verify(memory):
        changed = ask(memory, budget=2)
        assert changed and len(changed.steps) == 2
        assert changed.steps[0].effect.after != child.effect.after
        assert (
            memory.critic.judge(
                child.action.present, child.action.wanted, child.action.choice
            ).reply
            == 1
        )
        assert (
            memory.critic.judge(
                last.adoption.present, last.adoption.wanted, last.adoption.choice
            ).reply
            == -10
        )
        assert (
            memory.critic.action_value(
                last.action.present, last.action.wanted, last.action.choice
            )
            == 0
        )

    verify(life)
    memory = life.memory._memory
    store = memory._store
    goals = [
        event
        for entry in store.entries
        if (event := EncodedExperience.from_bytes(entry.payload).experience).role
        == "desired_state"
    ]
    assert goals and all("private" not in event.content_json for event in goals)
    for entry in store.entries:
        assert entry.receipt is not None
    memory.close()
    store.snapshot = None
    restarted = ContinuingMemory(store, "test-life")
    try:
        assert restarted.sequence == len(store.entries)
        verify(GoalRecall(coordinator(restarted)))
    finally:
        restarted.close()


def test_primitive_feedback_and_support_control_the_available_commands(life):
    for command in ("turn", "press"):
        teach(life, "off", command, "lit")
    first = ask(life)
    assert first and len(first.steps) == 1
    previous = first.steps[0]
    assert previous.adoption is None
    life.critic.review(previous.action, {"phase": "off"}, execution_id="failed")
    if previous.action.reply == 1:
        retry = ask(life)
        assert retry and retry.steps[0].action.reply == -10
        life.critic.review(
            retry.steps[0].action, {"phase": "off"}, execution_id="retry"
        )
    second = ask(life)
    assert second and second.steps[0].effect.action != previous.effect.action
    assert (
        life.plan({"phase": "off"}, {"phase": "lit"}, allowed=lambda effect: False)
        is None
    )
    assert (
        life.plan(
            {"phase": "off"},
            {"phase": "lit", "color": "blue"},
            allowed=lambda effect: True,
        )
        is None
    )


def test_observed_outcomes_override_predictions_and_do_not_reward_changed_context(life):
    teach(life, "off", "press", "lit")
    planned = ask(life)
    assert planned
    intended = planned.steps[0]

    def attempt(before, after, success):
        life.observe(
            intended.effect.model_copy(
                update={"before": {"phase": before}, "after": {"phase": after}}
            ),
            source="sensor",
            execution_id="attempt",
            decision=intended.model_dump(mode="json"),
            succeeded=success,
        )

    # A changed scene didn't take the proposed action on the judged evidence.
    attempt("other", "other", False)
    assert ask(life).utility == 0
    attempt("off", "off", False)
    discouraged = ask(life).steps[0]
    assert discouraged.action.reply == -10
    # A disfavored action can still work. A correct new outcome must count
    # against the earlier negative prediction instead of reinforcing it.
    for idx in range(2):
        current = ask(life).steps[0]
        life.observe(
            current.effect,
            source="sensor",
            execution_id=str(idx),
            decision=current.model_dump(mode="json"),
        )
    assert ask(life).steps[0].action.reply == 1
    assert (
        life.plan({"phase": "off"}, {"event_id": "private"}, allowed=lambda e: True)
        is None
    )


def test_cycles_abstain_and_a_budget_cannot_turn_a_prefix_into_a_plan(life):
    teach(life, "ready", "switch", "lit")
    teach(life, "standby", "warm", "ready")
    teach(life, "ready", "cool", "standby")
    assert ask(life) is None
    teach(life, "off", "enter", "standby")
    assert ask(life, budget=2) is None
    route = ask(life, budget=3)
    assert route and [s.effect.action for s in route.steps] == [
        "enter",
        "warm",
        "switch",
    ]
    satisfied = life.plan(
        {"phase": "lit", "bright": True}, {"phase": "lit"}, allowed=lambda e: False
    )
    assert satisfied is not None and not satisfied.steps


def test_actor_orders_actions_before_the_critic_judges_the_choice(life, monkeypatch):
    for command in ("press", "turn"):
        teach(life, "off", command, "lit")
    contacted = []
    judge = life.critic.judge

    def track(present, wanted, choice):
        contacted.append(choice["action"])
        return judge(present, wanted, choice)

    monkeypatch.setattr(life.critic, "judge", track)
    route = ask(life)
    assert route and contacted == [route.steps[0].effect.action]
    assert route.utility == 0
    assert not life.plan({"phase": "off"}, {"phase": "lit"}, allowed=lambda _: False)
    assert len(contacted) == 1


def test_previous_scores_are_ignored_on_read_and_omitted_on_write(life):
    teach(life, "off", "press", "lit")
    first = ask(life).steps[0]
    legacy = first.model_dump(mode="json")
    # Historical plans predate decision-time feedback references.
    legacy["action"].pop("feedback_ref")
    legacy["action"].update(value=4836, balance=22)
    life.observe(first.effect, decision=legacy, source="sensor", execution_id="run")
    assert ask(life).utility == first.action.reply
    feedback = [
        event.content["decision"]
        for entry in life.memory._memory._store.entries
        if (event := EncodedExperience.from_bytes(entry.payload).experience).role
        == "action_feedback"
    ]
    assert feedback == [first.action.model_dump(mode="json", exclude={"feedback_ref"})]
    assert set(feedback[0]) == {"present", "wanted", "choice", "reply"}


def test_immediate_action_uses_current_evidence_even_when_recalled_from_a_partial_scene(
    life,
):
    teach(life, "off", "press", "lit")
    original = ask(life).steps[0]
    life.critic.review(original.action, {"phase": "lit"}, execution_id="original")
    assert ask(life).utility == original.action.reply

    here = {"phase": "off", "light": "blue"}
    target = {"phase": "lit"}

    def current():
        return life.plan(here, target, allowed=lambda _: True)

    proposal = current()
    assert proposal.utility == 0
    step = proposal.steps[0]
    assert step.action.present == here
    # A result from the older scene cannot pay for this new decision.
    life.observe(
        original.effect,
        execution_id="changed",
        source="sensor",
        decision=step.model_dump(mode="json"),
    )
    assert current().utility == 0
    life.observe(
        step.effect.model_copy(update={"before": here}),
        execution_id="actual",
        source="sensor",
        decision=step.model_dump(mode="json"),
    )
    assert current().utility == step.action.reply
    assert ask(life).utility == original.action.reply
