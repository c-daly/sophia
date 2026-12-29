# Teaching a placement through the existing planner

Use a disposable scene with Sophia’s pick-and-place fixture seeded, continuing
memory available and a fresh memory life. Posting a scene replaces the current
state. A successful simulated execution supplies experience to that life.

## First demonstration

1. Send `POST /plan` with the original goal.

   ```json
   {"goal":{"description":"red block in bin","target_state":"red_block_in_bin"}}
   ```

2. Send `POST /execute` with `{"plan_id":"<returned plan_id>","dry_run":false}`.
   Verify all four steps succeeded and `GET /state` shows the block released in
   the bin. A dry run leaves memory and the scene alone. Individual steps can
   be executed with the existing zero-based `step_index`.

The graph supplies the initial demonstration. Sophia records relative
observations before and after each committed command in continuing Cliste memory.
The scene translator binds colors to participants and asks for containment.
The same planner can ask for any observed relation, including a partial state.
For example, the remembered result of releasing the block suggests holding it
over the destination as a possible intermediate goal. Each intermediate uses
the same Cliste goal construction, with its own desired state, future and need.
Scene handles stay with the simulator.

## How Sophia chooses a question

Sophia asks memory for changes that could produce the requested facts. The
critic evaluates each proposed command against the immediate goal. When the
command requires another state, it also evaluates adopting that state in the
context of the parent goal. The judgments determine which question to pursue
first. Unseen choices tie. On equal evidence, a command available in the
current scene takes precedence. Each search asks about a state at most once
and stops after 64 distinct questions by default. Missing support yields no
partial sequence.

A plan records the judgments made before dispatch. On execution a committed
observation gives the command feedback against its own goal. Reaching the
intermediate state earns local credit. Choosing it gets feedback when the
parent command is attempted and the resulting state is known. A successful
grasp and a failed release can therefore lead to different judgments. A
preview, an unselected alternative or a transaction retry supplies no feedback.
Sophia retains judgments and outcomes in the same memory as the observed
changes. Cliste supplies goal construction and recall. Sophia supplies the
recursive search, action evaluation and simulator bindings.

A structured `target_state` can also request a set of facts. For graph
planning each recalled action must match exactly one available action node
by `action_type` and semantic `participant`. Concrete command targets come
from those nodes. The graph example tests planning only. The tabletop
simulator supplies physical state changes and feedback for placement.

## Transfer

Post a new scene to `/state`. Use a fresh copy before each comparison.

```json
{
  "state": {
    "part_5": {"object_type":"block","color":"yellow","location":"table","grasped":false},
    "part_8": {"object_type":"block","color":"green","location":"table","grasped":false},
    "place_7": {"location_type":"container","color":"blue"},
    "place_2": {"location_type":"container","color":"orange"},
    "gripper": {"position":"home","holding":null}
  }
}
```

Use the same plan and execute requests. Apollo can also supply an empty
`target_state` with a description such as “Put a block in the blue bin.”
Use explicit target states for the following checks.

| Target state | Change to the scene | Expected observation |
| --- | --- | --- |
| `yellow_block_in_blue_bin` | Fresh life, before demonstration | No supported plan |
| `yellow_block_in_blue_bin` | After demonstration | Yellow in blue, green untouched |
| `yellow_block_in_blue_bin` | Yellow has `reachable: false` | No substitute |
| `block_in_blue_bin` | Yellow has `reachable: false` | Green in blue |
| `block_in_bin` | Yellow and blue bin have `reachable: false` | Green in orange |
| `block_in_bin` | Both bins have `reachable: false` | No motion |
| `yellow_block_in_blue_bin` | Gripper holds yellow at the block, yellow has `grasped: true` | Move and release |
| `yellow_block_in_blue_bin` | Yellow already released inside blue | No motion |

An omitted color leaves the corresponding role open. A block can still have
an observed color. The public API returns an empty list for both satisfaction
and lack of a route. Inspect the saved plan’s `planning_method` for
`satisfied`, `unavailable`, `graph` or `recall`. Attempting to execute an
unavailable placement returns HTTP 409. On a failed command, inspect the
partial result and replan from the last committed scene.

## What the check establishes

These are simulator observations. The test supplies the goals, perceptual
roles, reachability and action vocabulary. Sophia learns which observed
transitions connect those roles. The cold and missing-grasp controls check
dependence on experience. The already-held case compares against replaying
all four commands with new targets. A simple program that stores the same
transitions and searches them could also satisfy these cases.

Run `pytest tests/unit/cognition/test_placement*.py tests/unit/cognition/test_goal_recall.py` from Sophia. Include the
Talos checkout’s `src` on `PYTHONPATH` to replay the returned actions against
its independent pick-and-place simulator. That test checks final positions,
open grasps and the untouched distractor. Sophia’s HTTP executor uses its
own symbolic simulator. Physical motion requires a separate body connection.
