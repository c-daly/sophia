"""Recombine individual transitions across life boundaries through /plan and /execute."""

from importlib import import_module
from unittest.mock import Mock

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
    nodes["current_state"]["properties"] = {"phase": "off"}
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
            before = nodes["current_state"]["properties"]["phase"]
            result = {("off", "connect"): "ready", ("ready", "switch"): "lit"}
            return transition(
                before, command["action_type"], result[before, command["action_type"]]
            )

        execute(client, plan, dry_run=True)
        assert execute(client, plan)["results"][0]["status"] == "failed"
        monkeypatch.setattr(module._executor, "execute_observed", lambda _: None)
        assert execute(client, plan)["results"][0]["status"] == "failed"
        assert events(life, "action_feedback") == prior
        monkeypatch.setattr(module._executor, "execute_observed", instrument)
        first = execute(client, plan, step_index=0)
        assert first["overall_status"] == "success"
        assert nodes["current_state"]["properties"] == {"phase": "ready"}
        assert planner.get_state()["phase"] == "ready"
        assert len(propose(client, wanted)["plan"]) == 1
        assert execute(client, plan, step_index=1)["overall_status"] == "success"
        assert calls == ["connect", "switch"]
        assert nodes["current_state"]["properties"] == wanted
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
        return transition("off", "connect", "stalled")

    monkeypatch.setattr(module._executor, "execute_observed", stuck)
    nodes["current_state"]["properties"] = {"phase": "different"}
    assert execute(client, plan)["results"][0]["status"] == "failed"
    assert not dispatches and not events(life, "action_feedback")
    nodes["current_state"]["properties"] = {"phase": "off"}
    result = execute(client, plan)
    assert result["results"][0]["status"] == "failed"
    assert result["results"][0]["state_changes"] == {"phase": "stalled"}
    assert nodes["current_state"]["properties"] == {"phase": "stalled"}
    assert dispatches == ["connect"]
    judged = events(life, "action_feedback")
    assert [r["decision"] for r in judged] == [
        stored[0]["action"],
        stored[1]["adoption"],
    ]
    assert all(r["observed"] == {"phase": "stalled"} for r in judged)


def test_memory_outage_retains_completed_command_and_stops_dispatch(
    api, life, monkeypatch  # noqa: F811
):
    client, nodes = api
    module = import_module("sophia.api.app")
    nodes["current_state"]["properties"] = {"phase": "off", "volume": 4}
    for a, b, c in [("off", "connect", "ready"), ("ready", "switch", "lit")]:
        register(module._planner, b)
        life.record(transition(a, b, c), execution_id="demo", source="sensor")
    plan = propose(client, {"phase": "lit"})
    motor = Mock(return_value=transition("off", "connect", "ready"))
    monkeypatch.setattr(module._executor, "execute_observed", motor)
    monkeypatch.setattr(life, "observe", Mock(side_effect=ConnectionError("lost")))
    result = execute(client, plan)
    assert result["execution_id"] and result["overall_status"] == "partial"
    assert motor.call_count == len(result["results"]) == 1
    done = result["results"][0]
    assert done["status"] == "success" and "Memory" in done["message"]
    assert done["state_changes"] == {"phase": "ready"}
    assert nodes["current_state"]["properties"] == {"phase": "ready", "volume": 4}
    assert module._planner.get_state()["phase"] == "ready"
    assert execute(client, plan)["results"][0]["status"] == "failed"
    assert motor.call_count == 1


def test_nested_handles_survive_observed_writes_and_stay_outside_credit(
    api, life, monkeypatch  # noqa: F811
):
    client, nodes = api
    module = import_module("sophia.api.app")
    register(module._planner, "switch")
    nodes["current_state"]["properties"] = {
        "lamp": {"id": "unit_34", "on": False},
        "request_id": "source_request",
    }
    before = {"lamp": {"on": False}}
    target = {"lamp": {"on": True}}
    measured = Effect(before=before, action="switch", participant="lamp", after=target)
    life.record(measured, execution_id="demo", source="instrument")
    ready = propose(client, target)
    sensor = Mock(return_value=measured)
    monkeypatch.setattr(module._executor, "execute_observed", sensor)
    outcome = execute(client, ready)
    assert outcome["overall_status"] == "success"
    assert outcome["results"][0]["state_changes"] == target
    assert sensor.call_count == 1
    expected = {"lamp": {"id": "unit_34", "on": True}, "request_id": "source_request"}
    assert nodes["current_state"]["properties"] == expected
    assert module._planner.get_state()["lamp"] == expected["lamp"]
    assert measured.after == {"lamp": {"on": True}}
    (response,) = events(life, "action_feedback")
    assert response["observed"] == target
    assert "unit_34" not in str(response) and "source_request" not in str(response)
