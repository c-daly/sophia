"""One supplied example, real continuing memory and no target-scene action graph."""

from copy import deepcopy

import pytest

from sophia.cognition.continuing_memory import ContinuingMemory
from sophia.cognition.goal_recall import GoalRecall
from sophia.cognition.placement_experience import observe
from sophia.planner import Planner
from sophia.planner.tabletop import Binding, simulate_step
from tests.data import get_initial_state, load_pick_and_place_scenario
from tests.unit.cognition.test_continuing_memory import JournalDouble, coordinator

pytestmark = pytest.mark.unit


@pytest.fixture
def life():
    memory = ContinuingMemory(JournalDouble(), "test-life")
    try:
        yield GoalRecall(coordinator(memory))
    finally:
        memory.close()


def scene():
    return {
        "part_5": {
            "object_type": "block",
            "color": "yellow",
            "location": "table",
            "grasped": False,
        },
        "part_8": {
            "object_type": "block",
            "color": "green",
            "location": "table",
            "grasped": False,
        },
        "place_7": {"location_type": "container", "color": "blue"},
        "place_2": {"location_type": "container", "color": "orange"},
        "gripper": {"position": "home", "holding": None},
    }


def demonstration():
    state = get_initial_state()
    teacher = Planner(load_pick_and_place_scenario())
    teacher.update_state(state)
    pair = Binding("red_block", "bin")
    changes = []
    for step in teacher.plan({"target_state": "red_block_in_bin"}):
        before = deepcopy(state)
        simulate_step(state, pair, step)
        changes.append((pair, before, step, deepcopy(state)))
    assert state["red_block"]["location"] == "bin"
    return changes


def test_transfer_requires_a_complete_path_of_recalled_effects(life):
    state = scene()
    planner = Planner(experience=life)
    planner.update_state(state)
    goal = {"target_state": "yellow_block_in_blue_bin"}
    assert not planner.plan(goal)
    demo = demonstration()
    # No order or plan label is supplied. Withhold the grasp consequence.
    for index in [3, 0, 2]:
        observe(life, *demo[index], execution_id=str(index), source="test_simulator")
    assert not planner.plan(goal)
    observe(life, *demo[1], execution_id="grasp", source="test_simulator")
    plan = planner.plan(goal)
    assert [step["target"] for step in plan] == [
        "part_5",
        "part_5",
        "place_7",
        "part_5",
    ]
    assert planner.get_state() == scene()
    # Starting while carrying needs only the remaining two commands.
    state["gripper"].update(position="part_5", holding="part_5")
    state["part_5"]["grasped"] = True
    assert planner.propose(goal, state).steps == plan[2:]
    state["gripper"]["position"] = "place_7"
    assert planner.propose(goal, state).steps == plan[3:]


def test_color_omission_rebinds_only_the_unspecified_participant(life):
    planner = Planner(load_pick_and_place_scenario(), experience=life)
    for transition in demonstration():
        observe(life, *transition, execution_id="demo", source="test_simulator")
    state = scene()
    state["part_5"]["reachable"] = False
    assert not planner.propose(
        {"target_state": "yellow_block_in_blue_bin"}, state
    ).steps
    goal = {"target_state": "block_in_blue_bin"}
    proposal = planner.propose(goal, state)
    assert proposal.binding == Binding("part_8", "place_7")
    state["place_7"]["reachable"] = False
    assert not planner.propose(goal, state).steps
    assert planner.propose({"target_state": "block_in_bin"}, state).binding == Binding(
        "part_8", "place_2"
    )
    # Keep the seed graph present. Its default bin is absent from this scene.
    state["place_2"]["reachable"] = False
    assert (
        planner.propose({"target_state": "block_in_bin"}, state).method == "unavailable"
    )
    state["part_5"]["location"] = "place_7"
    assert planner.propose(goal, state).method == "satisfied"
    assert not planner.propose(goal, state).steps


def test_apollo_goal_uses_description_only_for_an_unspecified_target(life):
    planner = Planner(experience=life)
    for transition in demonstration():
        observe(life, *transition, execution_id="teach", source="test_simulator")
    state = scene()
    state["part_5"]["reachable"] = False
    planner.update_state(state)
    goal = {"description": "Put a block in the blue bin.", "target_state": ""}
    assert planner.plan(goal) == planner.plan({"target_state": "block_in_blue_bin"})
    assert planner.plan(goal)[0]["target"] == "part_8"
    assert not planner.plan({**goal, "target_state": "yellow_block_in_blue_bin"})
    assert not planner.plan({**goal, "description": "Don't put a block in a bin."})
    assert not planner.plan(
        {**goal, "description": "Put any block in the blue bin and wait."}
    )


def test_same_scene_role_replay_fails_when_the_block_is_already_held(life):
    pair = Binding("part_5", "place_7")
    replay = []
    for transition in demonstration():
        observe(life, *transition, execution_id="teach", source="test_simulator")
        replay.append(pair.action(*transition[0].command(transition[2])))
    state = scene()
    state["gripper"].update(position=pair.block, holding=pair.block)
    state[pair.block].update(grasped=True, location="gripper")
    with pytest.raises(ValueError):
        simulate_step(deepcopy(state), pair, replay[0])
    proposal = Planner(experience=life).propose(
        {"target_state": "yellow_block_in_blue_bin"}, state
    )
    for step in proposal.steps:
        simulate_step(state, pair, step)
    assert state[pair.block]["location"] == pair.bin
    assert state["gripper"]["holding"] is None
    assert len(proposal.steps) == 2


def test_optional_talos_replay_checks_positions_after_transfer(life):
    """Replay the public actions in the sibling simulator when it is installed."""
    talos = pytest.importorskip("talos.scenarios.pick_and_place")
    import numpy as np

    for example in demonstration():
        observe(life, *example, execution_id="demo", source="test_simulator")
    planner = Planner(experience=life)
    for target, expected, destination, blocked in [
        ("yellow_block_in_blue_bin", "part_5", "place_7", []),
        ("block_in_blue_bin", "part_8", "place_7", ["part_5"]),
        ("block_in_bin", "part_8", "place_2", ["part_5", "place_7"]),
    ]:
        state = scene()
        for name in blocked:
            state[name]["reachable"] = False
        sim = talos.PickAndPlaceScenario()
        # Deliberately opaque names. Talos receives only commands and positions.
        sim.objects = {"part_5": sim.objects["block"], "part_8": sim.objects["cup"]}
        sim.locations = {
            "place_2": sim.locations["table"],
            "place_7": sim.locations["shelf"],
        }
        original = sim.get_state()["objects"]
        for command in planner.propose({"target_state": target}, state).steps:
            entity = command["target"]
            assert entity not in blocked
            if command["action_type"] == "MOVE":
                if entity in sim.objects:
                    assert sim.move_to_object(entity)
                else:
                    assert sim.move_to_location(entity)
            elif command["action_type"] == "GRASP":
                assert sim.grasp_object(entity)
            else:
                assert command["action_type"] == "RELEASE"
                assert sim.release_object()
        result = sim.get_state()["objects"]
        for item, value in result.items():
            assert not value["grasped"]
            position = (
                sim.locations[destination]
                if item == expected
                else original[item]["position"]
            )
            np.testing.assert_allclose(value["position"], position)
