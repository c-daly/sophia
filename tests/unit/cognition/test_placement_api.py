"""Exercise the original REST payloads with a transactional scene double."""

from copy import deepcopy
from importlib import import_module
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from sophia.cognition.experience import EncodedExperience
from sophia.executor import Executor
from sophia.planner import Planner
from tests.data import get_initial_state, load_pick_and_place_scenario
from tests.unit.cognition.test_placement_experience import life, scene  # noqa: F401

pytestmark = pytest.mark.unit


@pytest.fixture
def api(monkeypatch, life):  # noqa: F811
    module = import_module("sophia.api.app")
    graph = Mock()
    nodes = {"current_state": {"properties": get_initial_state()}}
    graph.get_node.side_effect = nodes.get
    graph.get_nodes_batch.side_effect = lambda ids: [
        nodes[key] for key in ids if key in nodes
    ]

    def add_node(**values):
        nodes[values["uuid"]] = {**values, "type": values["node_type"]}

    def update_node(uuid, properties):
        nodes[uuid]["properties"].update(properties)
        return uuid

    def transform(apply, **kwargs):
        # Simulate a managed transaction retry before commit.
        old = nodes["current_state"]["properties"]
        apply(deepcopy(old))
        new = apply(deepcopy(old))
        if new is not None:
            nodes["current_state"]["properties"] = {
                **new,
                "links": {"execution_id": kwargs["execution_id"]},
            }
        return old, new

    graph.add_node.side_effect = add_node
    graph.update_node.side_effect = update_node
    graph.update_current_state.side_effect = transform
    monkeypatch.setenv("SOPHIA_API_TOKEN", "tabletop-test")
    monkeypatch.setattr(module, "_hcg_client", graph)
    monkeypatch.setattr(
        module, "_planner", Planner(load_pick_and_place_scenario(), experience=life)
    )
    monkeypatch.setattr(module, "_executor", Executor())
    monkeypatch.setattr(module, "_feedback_dispatcher", None)
    client = TestClient(
        module.create_app(), headers={"Authorization": "Bearer tabletop-test"}
    )
    yield client, nodes
    client.close()


def propose(client, target):
    goal = {"target_state": target, "description": "pick and place"}
    response = client.post("/plan", json={"goal": goal})
    assert response.status_code == 201, response.text
    assert response.json()["goal"] == goal
    return response.json()


def execute(client, plan, **kwargs):
    response = client.post("/execute", json={"plan_id": plan["plan_id"], **kwargs})
    assert response.status_code == 201, response.text
    return response.json()


def events(experience, role):
    entries = experience.memory._memory._store.entries
    return [
        item.content
        for entry in entries
        if (item := EncodedExperience.from_bytes(entry.payload).experience).role == role
    ]


def test_original_client_teaches_then_transfers_and_replans(api, life):  # noqa: F811
    client, nodes = api
    plan = propose(client, "red_block_in_bin")
    assert len(plan["plan"]) == 4
    # Reuse a plan already persisted by the original planner.
    nodes[plan["plan_id"]]["properties"].pop("placement")
    execute(client, plan, dry_run=True)
    assert not events(life, "action_effect")
    assert not events(life, "action_feedback")
    assert nodes["current_state"]["properties"] == get_initial_state()
    execute(client, plan, step_index=0)
    assert nodes["current_state"]["properties"]["red_block"]["location"] == "table"
    for index in range(1, 4):
        result = execute(client, plan, step_index=index)
        assert result["overall_status"] == "success"
    assert nodes["current_state"]["properties"]["red_block"]["location"] == "bin"
    # One effect per committed command despite retries.
    assert len(events(life, "action_effect")) == 4
    assert not events(life, "action_feedback")
    nodes["current_state"]["properties"] = scene()
    target = "yellow_block_in_blue_bin"
    adapted = propose(client, target)
    assert nodes[adapted["plan_id"]]["properties"]["planning_method"] == "recall"
    for step in adapted["plan"]:
        assert nodes[step["id"]]["properties"]["target"] == step["target"]
    nodes["current_state"]["properties"]["part_5"]["graspable"] = False
    execute(client, adapted, dry_run=True)
    assert not events(life, "action_feedback")
    failed = execute(client, adapted)
    feedback = events(life, "action_feedback")
    # MOVE reached its own goal. GRASP failed. The three choices to
    # pursue intermediate goals unwind, including the two outer frames.
    assert len(feedback) == 5
    stored = nodes[adapted["plan_id"]]["properties"]["decisions"]
    assert [f["decision"] for f in feedback[2:]] == [d["adoption"] for d in stored[1:]]
    assert all(f["observed"] == feedback[1]["observed"] for f in feedback[2:])
    assert feedback[0]["observed"]["at"] == "block"
    assert feedback[1]["decision"]["choice"]["action"] == "GRASP"
    assert not feedback[1]["observed"]["holding"]
    assert feedback[2]["decision"]["choice"]["wanted"] == {
        "at": "block",
        "holding": False,
        "inside": False,
    }
    assert len(events(life, "action_effect")) == 5
    assert failed["overall_status"] == "partial"
    assert [r["status"] for r in failed["results"]] == ["success", "failed"]
    assert nodes["current_state"]["properties"]["part_5"]["location"] == "table"
    nodes["current_state"]["properties"]["part_5"]["graspable"] = True
    again = propose(client, target)
    assert again["plan"] == adapted["plan"][1:]
    result = execute(client, again)
    assert result["overall_status"] == "success"
    assert result["results"][-1]["state_changes"]["part_5"]["location"] == "place_7"
    assert nodes["current_state"]["properties"]["part_8"]["location"] == "table"
    done = propose(client, target)
    assert done["plan"] == []
    assert execute(client, done)["overall_status"] == "success"


def test_missing_experience_cannot_execute_an_empty_plan(api):
    client, nodes = api
    nodes["current_state"]["properties"] = scene()
    plan = propose(client, "block_in_bin")
    assert plan["plan"] == []
    response = client.post("/execute", json={"plan_id": plan["plan_id"]})
    assert response.status_code == 409
    assert nodes["current_state"]["properties"] == scene()


def test_legacy_object_only_snapshot_resumes_with_and_without_memory(api):
    client, nodes = api
    for _ in range(2):
        nodes["current_state"]["properties"] = {
            "red_block": {"location": "table", "grasped": True}
        }
        plan = propose(client, "red_block_in_bin")
        assert [step["action_type"] for step in plan["plan"]] == ["MOVE", "RELEASE"]
        assert plan["plan"][0]["target"] == "bin"
        result = execute(client, plan)
        assert result["results"][-1]["state_changes"]["red_block"] == {
            "location": "bin",
            "grasped": False,
        }


def test_release_depends_on_destination_when_block_already_held(api):
    client, nodes = api
    demo = propose(client, "red_block_in_bin")
    execute(client, demo)
    state = scene()
    state["part_5"].update(grasped=True, location="gripper", reachable=False)
    state["gripper"].update(holding="part_5", position="part_5")
    nodes["current_state"]["properties"] = state
    resumed = propose(client, "yellow_block_in_blue_bin")
    assert [s["action_type"] for s in resumed["plan"]] == ["MOVE", "RELEASE"]
    assert execute(client, resumed)["overall_status"] == "success"
    assert nodes["current_state"]["properties"]["part_5"]["location"] == "place_7"
    state["place_7"]["reachable"] = False
    nodes["current_state"]["properties"] = state
    assert propose(client, "yellow_block_in_blue_bin")["plan"] == []


def _transfer(api):
    client, nodes = api
    execute(client, propose(client, "red_block_in_bin"))
    nodes["current_state"]["properties"] = scene()
    return propose(client, "yellow_block_in_blue_bin")


@pytest.mark.parametrize("replan", [True, False])
def test_only_pursued_prerequisites_receive_credit(api, life, replan):  # noqa: F811
    client, nodes = api
    plan = _transfer(api)
    decisions = nodes[plan["plan_id"]]["properties"]["decisions"]
    assert all("value" not in d["action"] for d in decisions)
    assert all("value" not in (d["adoption"] or {}) for d in decisions)

    for index in range(3):
        result = execute(client, plan, step_index=index)
        assert result["overall_status"] == "success"
    assert len(events(life, "action_feedback")) == 5
    if replan:
        plan = propose(client, "yellow_block_in_blue_bin")
        assert len(plan["plan"]) == 1
        result = execute(client, plan)
    else:
        result = execute(client, plan, step_index=3)
    assert result["overall_status"] == "success"
    reviews = events(life, "action_feedback")
    assert len(reviews) == 7
    assert [r["decision"] for r in reviews if "wanted" in r["decision"]["choice"]] == [
        d["adoption"] for d in decisions[1:]
    ]
    assert all("value" not in r["decision"] for r in reviews)


def test_dispatching_only_last_step_never_credits_skipped_choices(
    api, life  # noqa: F811
):
    client, nodes = api
    plan = _transfer(api)
    state = nodes["current_state"]["properties"]
    state["part_5"].update(grasped=True, location="gripper")
    state["gripper"].update(position="place_7", holding="part_5")
    assert execute(client, plan, step_index=3)["overall_status"] == "success"
    (review,) = events(life, "action_feedback")
    assert review["decision"]["choice"]["action"] == "RELEASE"


def test_memory_error_reports_committed_step_without_repeating_it(
    api, life, monkeypatch  # noqa: F811
):
    client, nodes = api
    plan = _transfer(api)

    def fail(*args, **kwargs):
        raise ConnectionError("lost")

    monkeypatch.setattr(life, "observe", fail)
    result = execute(client, plan, step_index=0)
    assert result["overall_status"] == "partial"
    (step,) = result["results"]
    assert step["status"] == "success" and "Memory" in step["message"]
    assert nodes["current_state"]["properties"]["gripper"]["position"] == "part_5"
    assert not events(life, "action_feedback")


def test_failing_a_resumed_step_closes_original_choices_only_once(
    api, life  # noqa: F811
):
    client, nodes = api
    plan = _transfer(api)
    execute(client, plan, step_index=0)
    state = nodes["current_state"]["properties"]
    state["part_5"]["graspable"] = False
    failed = execute(client, plan, step_index=1)
    assert failed["overall_status"] == "partial"
    assert len(events(life, "action_feedback")) == 5
    execute(client, plan, step_index=1)
    reports = events(life, "action_feedback")
    assert len(reports) == 6
    assert reports[-1]["decision"]["choice"]["action"] == "GRASP"
