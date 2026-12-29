"""Transactional pick-and-place simulation for the existing executor."""

from __future__ import annotations

import logging
from copy import deepcopy
from dataclasses import asdict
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


def _pursued(
    client: HCGClient, state: State, plan_id: str, plan: State, offset: int
) -> tuple[str, int, list[State]]:
    """Recover the original choices only along a committed sequence of steps."""
    decisions = plan.get("decisions", [])[offset:]
    # A step dispatched on its own cannot establish an earlier adoption.
    current = (plan_id, offset, decisions if offset == 0 else [])
    links = state.get("links")
    previous_id = links.get("execution_id") if isinstance(links, dict) else None
    if not previous_id or not decisions:
        return current
    execution = client.get_node(previous_id)
    progress = execution["properties"].get("continuation") if execution else None
    if not progress:
        return current
    original = client.get_node(progress["plan_id"])
    if not original or original["properties"].get("placement") != plan.get("placement"):
        return current
    # Replanning can change replies. Preserve the commitments that led
    # here only when the remaining transitions and goals still agree.
    remaining = original["properties"]["decisions"][progress["next_step"] :]

    def route(items: list[State]) -> list[tuple[State, State]]:
        return [(d["effect"], d["action"]["wanted"]) for d in items]

    if route(remaining) != route(decisions):
        return current
    return progress["plan_id"], progress["next_step"], remaining


def execute_placement(
    client: HCGClient,
    planner: Planner,
    execution_id: str,
    plan_id: str,
    plan: State,
    steps: list[Step],
    *,
    step_index: int | None,
) -> tuple[list[dict[str, Any]], str | None, str | None]:
    """Stop at the first invalid action. Retain only committed observations.

    Graph progress commits with the scene. Memory sees only the committed attempt.
    """
    desired = Placement.parse(plan["goal"])
    pair = _binding(plan)
    history: list[tuple[State, Step, State]] = []
    failure: str | None = None
    failed_attempt: tuple[State, Step, State] | None = None

    decisions = plan.get("decisions", [])
    offset = step_index or 0
    pursued: list[State] = []

    def apply(state: State) -> State | None:
        nonlocal failure, failed_attempt, pursued
        pursued = []
        failed_attempt = None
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
        origin, start, pursued = _pursued(client, state, plan_id, plan, offset)
        if pursued and pursued[0]["effect"]["before"] != asdict(initial):
            pursued = []
        for step in steps:
            previous = deepcopy(state)
            try:
                simulate_step(state, pair, step)
            except ValueError as error:
                failure = str(error)
                failed_attempt = (previous, step, previous)
                break
            history.append((previous, step, deepcopy(state)))
        final = pair.observe(state)
        if step_index is None and failure is None and not (final and final.inside):
            raise ValueError("Commands did not achieve placement")
        if step_index is not None and history and len(pursued) > 1:
            client.update_node(
                execution_id,
                {"continuation": {"plan_id": origin, "next_step": start + 1}},
            )
        # A failed continuation also closes its outstanding adoptions.
        return state if history or (pursued and start > 0) else None

    _, current = client.update_current_state(
        apply, source="executor", execution_id=execution_id
    )
    if current is not None:
        planner.update_state(current)
    changes = [
        {key: value for key, value in after.items() if before.get(key) != value}
        for before, _, after in history
    ]
    warning = None
    if planner.experience is not None:
        from sophia.cognition.goal_evaluation import Appraisal
        from sophia.cognition.placement_experience import observe

        # Include the failed attempt for credit, never for effect recall. Its
        # unchanged scene is an observation only if the transaction completed.
        attempts = [*history, failed_attempt] if failed_attempt else history
        for index, (before, command, after) in enumerate(attempts):
            position = offset + index
            closing = (
                pursued[index:] if index == len(history) else pursued[index : index + 1]
            )
            try:
                observe(
                    planner.experience,
                    pair,
                    before,
                    command,
                    after,
                    execution_id=execution_id,
                    source="tabletop_simulator",
                    decision=decisions[position] if position < len(decisions) else None,
                    succeeded=index < len(history),
                    adoptions=tuple(
                        Appraisal.model_validate(d["adoption"])
                        for d in closing
                        if d.get("adoption") is not None
                    ),
                )
            except Exception:
                # The scene already committed. A retry must not replay the motion.
                logger.exception("Could not remember simulated placement effect")
                warning = (
                    "Memory write uncertain. Check the committed scene before retrying."
                )
                break
    return changes, failure, warning
