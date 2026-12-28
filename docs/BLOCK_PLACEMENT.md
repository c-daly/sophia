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

The graph supplies this first route. Sophia records relative observations
before and after each committed command through its continuing Cliste memory.
The planner works backward from the desired containment relation through
recalled effects. Sophia supplies role abstraction, matching and shortest-path
search. It binds the block and bin to concrete targets in the current scene.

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

Run `pytest tests/unit/cognition/test_placement*.py` from Sophia. Include the
Talos checkout’s `src` on `PYTHONPATH` to replay the returned actions against
its independent pick-and-place simulator. That test checks final positions,
open grasps and the untouched distractor. Sophia’s HTTP executor uses its
own symbolic simulator. Physical motion requires a separate body connection.
