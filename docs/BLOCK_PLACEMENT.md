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
The requested relation can leave the color of either participant open.
For example, the remembered result of releasing the block suggests holding it
over the destination as a possible intermediate goal. Each intermediate uses
the same Cliste goal construction, with its own desired state, future and need.
Scene handles stay with the simulator.

## How Sophia chooses a question

Sophia recalls observed changes that could produce the requested facts.
Sophia ranks the supported alternatives from the feedback on past actions.
Immediate actions use the current scene, including any facts absent from
the recalled example. A future command uses its recalled preconditions.
Each goal can lead to a command or another goal. Each search asks about
a state at most once and stops after 64 distinct questions by default.
Missing evidence for a required step leaves the route unavailable.

Cliste provides the existing actor and critic rules in `cliste.core.credit`.
For matching evidence, the actor reconstructs its value from the replies
it acted on. An endorsement adds one and a warning resets the value to −10.
Equal values use a repeatable seeded ordering. A score is used during
planning only. The plan retains the pre-action reply so later feedback can
refer to the original decision.

A completed attempt supplies an observation. A teacher can correct the
critic's reply against the outcome, including a correct warning. Training
can use an independent oracle. When no oracle is supplied Sophia compares
the observed facts with the active goal. Missing evidence leaves the grade
open. A frozen evaluation skips feedback. Historical replies remain evidence
of what the actor heard even when the critic subsequently changes its advice.

## Following a plan

A successful grasp can receive credit even when placement fails. Each decision
to pursue a prerequisite is evaluated when its parent finishes. When stepping
through a plan, the execution linked to the current scene records progress.
If the next request resumes the same participants, goals and transitions,
the original decisions still apply. Jumping directly to the last command
supplies evidence for that command alone. A failed attempt closes the
outstanding choices. A preview trains neither actor nor critic.

The built-in simulator executes placement commands. An unsupported recalled
command returns a skipped step and partial status. A recalled effect alone
cannot establish that a command succeeded. If saving memory fails after a
scene change, the response reports partial status and retains the committed
changes. Check the current scene before continuing.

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
