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

Sophia recalls observed changes that could produce the requested facts.
Sophia orders supported alternatives by her accumulated values. Cliste evaluates the selected choice. That can be a command to take now or a
decision to adopt an intermediate goal. A command considered for a future
scene gets a separate judgment. Each search asks about a state at most once
and stops after 64 distinct questions by default. Missing evidence for a
required step yields no partial sequence.

Cliste gives a repeatable seeded reply for an unfamiliar context or a tied
history. The reply is +1 or −10. The actor chooses using the value of
the advice it has followed. An endorsement increments that value and a
warning resets it to −10. The actor uses a repeatable seeded order for
equal values. After the oracle corrects a mistaken endorsement, the actor
still retains its +1 until it follows advice again. The next decision can
therefore receive a different reply before the actor changes its pick.

A plan retains the reply made before dispatch. Only a committed attempt
can teach the critic. An immediate action is judged against its active goal.
Choosing a prerequisite receives credit once the parent outcome is known.
A successful grasp can therefore retain credit even if the subsequent
release fails. A preview, an unselected alternative and a retried database
transform supply no training evidence.

During training an external oracle can grade the committed reply against
independent ground truth. The critic earns +1 for an accurate endorsement
or warning and −1 for a mistake. The actor receives the original reply.
In ordinary use Sophia provides observed results. An unknown result leaves
the judgment ungraded. A frozen run consults retained evidence and skips
feedback. The same continuing memory retains these experiences across a
restart. Cliste owns the judgment and update rules in `cliste.core.credit`.
Sophia supplies semantic observations, the recursive search and simulator
bindings.

A structured `target_state` can also request a set of facts. For graph
planning each recalled action must match exactly one available action node
by `action_type` and semantic `participant`. Concrete command targets come
from those nodes. The plan retains each action and its adopted prerequisites. Install an observation adapter with
`create_app(executor=Executor(execute_observed=run))`. Supply a `run` callable that receives one grounded command
and returns an `Effect` with its measured before and after states, verb and
semantic participant. It receives neither the predicted state nor the grade.
A missing adapter, unknown outcome or changed context stops the run. The
default service has the tabletop simulator and leaves other recalled actions
unexecuted until an observing adapter is supplied. A dry run sends no commands.
Each measured scene updates the current graph state and the planner before
the next dispatch. A command that misses its goal still reports its measured
changes. If memory fails after the physical change, the response includes the
execution ID, completed steps, a warning, and partial status. Inspect the scene
before retrying. A witnessed failure closes the pending parent decisions, even if their
remaining commands were never attempted. A step dispatched on its own can
succeed while its higher goals remain open.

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
