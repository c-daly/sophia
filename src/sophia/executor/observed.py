"""Run grounded actions with observations supplied by their executor."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from sophia.cognition.goal_evaluation import matches, material
from sophia.cognition.goal_recall import Choice

if TYPE_CHECKING:
    from sophia.cognition.goal_recall import GoalRecall
    from sophia.executor.executor import Executor
    from sophia.planner.tabletop import State, Step


def execute_observed(
    executor: Executor,
    experience: GoalRecall,
    execution_id: str,
    plan: State,
    current: State,
    steps: list[Step],
    *,
    step_index: int | None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Stop at the first missing or contrary observation. Never replay predictions."""
    dispatch = executor.execute_observed
    decisions = plan["decisions"]
    changes: list[State] = []
    if dispatch is None:
        return changes, "No observing executor for this action"
    if len(decisions) != len(plan["steps"]):
        return changes, "Incomplete decision trace"
    for index, step in enumerate(steps):
        offset = index if step_index is None else step_index
        decision = decisions[offset]
        selected = Choice.model_validate(decision)
        predicted = selected.effect
        if predicted.action != step["action_type"]:
            return changes, "Command has changed since planning"
        if not current or not matches(material(current), predicted.before):
            return changes, "Precondition no longer holds"
        observed = dispatch(step.copy())
        if observed is None:
            return changes, "Outcome unobserved"
        if (
            observed.action != predicted.action
            or observed.participant != predicted.participant
            or not matches(material(observed.before), predicted.before)
        ):
            return changes, "Observed action or scene differs from the decision"
        if not observed.after:
            return changes, "Outcome unobserved"
        after = material(observed.after)
        current = after
        attained = matches(after, selected.action.wanted)
        experience.observe(
            observed,
            source="executor",
            execution_id=execution_id,
            decision=decision,
            pending=tuple(decisions[offset + 1 :]) if not attained else (),
        )
        if not attained:
            return changes, "Requested transition was not observed"
        changes.append({k: v for k, v in after.items() if observed.before.get(k) != v})
    return changes, None
