"""Recombine witnessed steps after restart and verify the limits of a preview."""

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


def test_parts_of_two_failed_attempts_transfer_after_restart(api, life):  # noqa: F811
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
                adoptions=() if completed else (final.adoption,),
            )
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
        planner.experience = GoalRecall(coordinator(restored))
        plan = propose(client, wanted)
        assert [s["action_type"] for s in plan["plan"]] == ["connect", "switch"]
        execute(client, plan, dry_run=True)
        result = execute(client, plan)
        assert result["overall_status"] == "partial"
        assert [step["status"] for step in result["results"]] == ["skipped"]
        assert nodes["current_state"]["properties"] == {"phase": "off"}
        assert events(planner.experience, "action_feedback") == prior
        assert not propose(client, {"phase": "unseen"})["plan"]
        assert not propose(client, {"phase": "lit", "color": "green"})["plan"]
    finally:
        restored.close()


def test_scene_handles_stay_outside_feedback(life):  # noqa: F811
    before = {"lamp": {"id": "unit_34", "on": False}, "request_id": "private"}
    after = {"lamp": {"id": "unit_34", "on": True}}
    measured = Effect(before=before, action="switch", participant="lamp", after=after)
    life.record(measured, execution_id="demo", source="instrument")
    route = life.plan(before, {"lamp": {"on": True}}, allowed=lambda _: True)
    assert route and len(route.steps) == 1
    life.observe(
        measured,
        execution_id="run",
        source="instrument",
        decision=route.steps[0].model_dump(mode="json"),
    )
    (report,) = events(life, "action_feedback")
    assert report["observed"] == {"lamp": {"on": True}}
    assert "unit_34" not in str(report) and "private" not in str(report)
    assert measured.after["lamp"]["id"] == "unit_34"
