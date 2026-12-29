"""Recombine individual transitions across life boundaries through /plan and /execute."""

from importlib import import_module

import pytest

from sophia.cognition.continuing_memory import ContinuingMemory
from sophia.cognition.goal_recall import Effect, GoalRecall
from sophia.knowledge_graph.node import Node
from tests.unit.cognition.test_continuing_memory import coordinator
from tests.unit.cognition.test_placement_api import (
    api,  # noqa: F401
    events,
    execute,
    propose,
)
from tests.unit.cognition.test_placement_experience import life  # noqa: F401

pytestmark = pytest.mark.unit


def register(planner, verb):
    planner.knowledge_graph.add_node(
        Node(
            uuid=verb,
            name=verb,
            type="action",
            properties={
                "action_type": verb,
                "participant": "lamp",
                "target": "unit_34",
            },
        )
    )


def transition(start, verb, finish):
    return Effect(
        before={"phase": start},
        action=verb,
        participant="lamp",
        after={"phase": finish},
    )


def test_parts_of_two_failed_attempts_transfer_after_restart(
    api, life, monkeypatch  # noqa: F811
):
    client, nodes = api
    module = import_module("sophia.api.app")
    planner = module._planner
    state = nodes["current_state"]["properties"] = {"phase": "off"}
    wanted = {"phase": "lit"}
    for verb in ("connect", "switch", "return"):
        register(planner, verb)

    # Outcomes come from the instrument. Neither attempt got home. The two
    # useful transitions come from different trials and arrive in reverse order.
    unsupported = propose(client, wanted)
    assert not unsupported["plan"]
    assert (
        client.post("/execute", json={"plan_id": unsupported["plan_id"]}).status_code
        == 409
    )
    carried = []
    for trial, good in (
        ("second", transition("ready", "switch", "lit")),
        ("first", transition("off", "connect", "ready")),
    ):
        # Supply only one local example and a plausible last step to a
        # different destination. No teacher sees the final transfer run.
        parent = {"phase": "home_" + trial}
        for example in (
            good,
            transition(good.after["phase"], "return", parent["phase"]),
        ):
            life.record(example, execution_id="demo", source="instrument")
        trial_plan = life.plan(good.before, parent, allowed=lambda _: True)
        assert trial_plan and len(trial_plan.steps) == 2
        child, final = trial_plan.steps
        assert child.effect == good
        for command, result, completed in [
            (child, good, True),
            (final, transition(good.after["phase"], "return", "stranded"), False),
        ]:
            life.observe(
                result,
                decision=command.model_dump(mode="json"),
                execution_id=trial,
                source="instrument",
                succeeded=completed,
            )
        carried.append(child.action)
        if trial == "second":
            assert not propose(client, wanted)["plan"]
    prior = events(life, "action_feedback")
    assert len(prior) == 6
    for entry in (prior[:3], prior[3:]):
        assert entry[0]["reward"] == (1 if entry[0]["decision"]["reply"] == 1 else -1)
        assert entry[2]["reward"] == (1 if entry[2]["decision"]["reply"] == -10 else -1)
    original = life.memory._memory
    store = original._store
    original.close()
    store.snapshot = None
    restored = ContinuingMemory(store, "test-life")
    try:
        recalled = GoalRecall(coordinator(restored))
        planner.experience = recalled
        plan = propose(client, wanted)
        assert [s["action_type"] for s in plan["plan"]] == ["connect", "switch"]
        decisions = nodes[plan["plan_id"]]["properties"]["decisions"]
        assert len(decisions) == 2
        for saved, previous in zip(decisions, reversed(carried), strict=True):
            assert saved["action"]["value"] == previous.reply
            assert saved["action"]["reply"] == 1
        assert events(life, "action_feedback") == prior
        calls = []

        def instrument(command):
            calls.append(command["action_type"])
            assert set(command) == {"id", "name", "action_type", "target"}
            assert command["target"] == "unit_34"
            before = state["phase"]
            result = {("off", "connect"): "ready", ("ready", "switch"): "lit"}
            state["phase"] = result[before, command["action_type"]]
            return transition(before, command["action_type"], state["phase"])

        execute(client, plan, dry_run=True)
        assert execute(client, plan)["results"][0]["status"] == "failed"
        monkeypatch.setattr(module._executor, "execute_observed", lambda _: None)
        assert execute(client, plan)["results"][0]["status"] == "failed"
        assert events(life, "action_feedback") == prior
        monkeypatch.setattr(module._executor, "execute_observed", instrument)
        assert execute(client, plan)["overall_status"] == "success"
        assert calls == ["connect", "switch"] and state == wanted
        reports = events(life, "action_feedback")[len(prior) :]
        assert [r["decision"] for r in reports] == [
            decisions[0]["action"],
            decisions[1]["action"],
            decisions[1]["adoption"],
        ]
        assert [r["observed"]["phase"] for r in reports] == ["ready", "lit", "lit"]
        assert all(r["teacher"] == "observation" for r in reports)
        assert not propose(client, {"phase": "unseen"})["plan"]
        assert not propose(client, {"phase": "off"})["plan"]
        assert not propose(client, {"phase": "lit", "color": "green"})["plan"]
    finally:
        restored.close()


def test_early_failure_grades_only_attempt_and_adopted_subgoal(
    api, life, monkeypatch  # noqa: F811
):
    client, nodes = api
    module = import_module("sophia.api.app")
    nodes["current_state"]["properties"] = {"phase": "off"}
    for start, verb, end in [("off", "connect", "ready"), ("ready", "switch", "lit")]:
        register(module._planner, verb)
        life.record(
            transition(start, verb, end), execution_id="demo", source="instrument"
        )
    plan = propose(client, {"phase": "lit"})
    stored = nodes[plan["plan_id"]]["properties"]["decisions"]
    dispatches = []

    def stuck(step):
        dispatches.append(step["action_type"])
        return transition("off", "connect", "off")

    monkeypatch.setattr(module._executor, "execute_observed", stuck)
    nodes["current_state"]["properties"] = {"phase": "different"}
    assert execute(client, plan)["results"][0]["status"] == "failed"
    assert not dispatches and not events(life, "action_feedback")
    nodes["current_state"]["properties"] = {"phase": "off"}
    result = execute(client, plan)
    assert result["results"][0]["status"] == "failed"
    assert dispatches == ["connect"]
    judged = events(life, "action_feedback")
    assert [r["decision"] for r in judged] == [
        stored[0]["action"],
        stored[1]["adoption"],
    ]
    assert all(r["observed"] == {"phase": "off"} for r in judged)
