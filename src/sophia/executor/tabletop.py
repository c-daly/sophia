"""Transactional pick-and-place simulation for the existing executor."""

from __future__ import annotations

import logging
from copy import deepcopy
from typing import TYPE_CHECKING, Any

from sophia.planner.tabletop import Binding, Placement, State, Step, simulate_step

if TYPE_CHECKING:
    from sophia.hcg_client.client import HCGClient
    from sophia.planner.planner import Planner

logger = logging.getLogger(__name__)


def _binding(plan: State) -> Binding:
    """Older stored plans carry only the original concrete step targets."""
    if "placement" in plan:
        if not plan["placement"]:
            raise ValueError("No supported path to the requested placement")
        return Binding(**plan["placement"])
    steps = plan.get("steps", [])
    blocks = {
        s["target"]
        for s in steps
        if s.get("action_type") == "GRASP" and s.get("target")
    }
    bins = {
        s["target"] for s in steps if s.get("action_type") == "MOVE" and s.get("target")
    } - blocks
    if len(blocks) == len(bins) == 1:
        return Binding(blocks.pop(), bins.pop())
    raise ValueError("Stored plan requires replanning")


def execute_placement(
    client: HCGClient,
    planner: Planner,
    execution_id: str,
    plan: State,
    steps: list[Step],
    *,
    single_step: bool,
) -> tuple[list[dict[str, Any]], str | None]:
    """Stop at the first invalid action. Retain only committed observations.

    Neo4j may retry the transform, so all external writes happen after it returns.
    """
    desired = Placement.parse(plan["goal"])
    pair = _binding(plan)
    history: list[tuple[State, Step, State]] = []
    failure: str | None = None

    def apply(state: State) -> State | None:
        nonlocal failure
        history.clear()
        failure = None
        if desired is None or pair not in desired.bindings(
            state, planner.knowledge_graph
        ):
            raise ValueError("Placement participants have changed")
        initial = pair.observe(state)
        if initial is None:
            raise ValueError("Inconsistent scene or occupied gripper")
        if initial.inside:
            if steps:
                raise ValueError("Placement already satisfied, replan")
            return None
        if not steps:
            raise ValueError("No supported path to the requested placement")
        for step in steps:
            previous = deepcopy(state)
            try:
                simulate_step(state, pair, step)
            except ValueError as error:
                failure = str(error)
                break
            history.append((previous, step, deepcopy(state)))
        final = pair.observe(state)
        if not single_step and failure is None and not (final and final.inside):
            raise ValueError("Commands did not achieve placement")
        return state if history else None

    _, current = client.update_current_state(
        apply, source="executor", execution_id=execution_id
    )
    if current is not None:
        planner.update_state(current)
    changes = [
        {key: value for key, value in after.items() if before.get(key) != value}
        for before, _, after in history
    ]
    if planner.experience is not None:
        for before, command, after in history:
            try:
                planner.experience.observe(
                    pair,
                    before,
                    command,
                    after,
                    execution_id=execution_id,
                    source="tabletop_simulator",
                )
            except Exception:
                # The scene already committed. A retry must not replay the motion.
                logger.exception("Could not remember simulated placement effect")
                break
    return changes, failure
