"""Run grounded actions with observations supplied by their executor."""

from __future__ import annotations

import logging
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from sophia.cognition.experience_content import separate, restore
from sophia.cognition.goal_evaluation import matches, material
from sophia.cognition.goal_recall import Choice

if TYPE_CHECKING:
    from sophia.hcg_client.client import HCGClient
    from sophia.planner.planner import Planner
    from sophia.executor.executor import Executor
    from sophia.planner.tabletop import State, Step


logger = logging.getLogger(__name__)


@dataclass
class ObservedRun:
    """Preserve completed transitions independently of the reason for stopping."""

    changes: list[State] = field(default_factory=list)
    failure: str | None = None
    failed_changes: State = field(default_factory=dict)
    warning: str | None = None


def execute_observed(
    executor: Executor,
    client: HCGClient,
    planner: Planner,
    execution_id: str,
    plan: State,
    steps: list[Step],
    *,
    step_index: int | None,
) -> ObservedRun:
    """Persist each observation before feedback. Dispatch stays outside retryable writes."""
    dispatch = executor.execute_observed
    memory = planner.experience
    decisions = plan["decisions"]
    run = ObservedRun()
    if dispatch is None or memory is None:
        return ObservedRun(failure="No observing executor for this action")
    if len(decisions) != len(plan["steps"]):
        return ObservedRun(failure="Incomplete decision trace")
    for index, step in enumerate(steps):
        offset = index if step_index is None else step_index
        decision = decisions[offset]
        selected = Choice.model_validate(decision)
        predicted = selected.effect
        try:
            scene = client.get_node("current_state")
            current = scene["properties"] if scene else {}
            if predicted.action != step["action_type"]:
                run.failure = "Command changed since planning"
                break
            if not current or not matches(material(current), predicted.before):
                run.failure = "Precondition no longer holds"
                break
            observed = dispatch(step.copy())
        except Exception:
            logger.exception("Dispatch interrupted for execution %s", execution_id)
            run.failure = "Dispatch interrupted. Check the scene before retrying."
            break
        if observed is None or not observed.before or not observed.after:
            run.failure = "Outcome unobserved. Check the scene before retrying."
            break
        try:
            before, after = material(observed.before), material(observed.after)
        except ValueError:
            run.failure = (
                "Scene facts unavailable. Inspect the outcome before retrying."
            )
            break
        delta = {k: v for k, v in after.items() if k not in before or before[k] != v}
        consistent = (
            observed.action == predicted.action
            and observed.participant == predicted.participant
            and matches(before, predicted.before)
        )
        attained = consistent and matches(after, selected.action.wanted)
        if attained:
            run.changes.append(delta)
        else:
            run.failed_changes = delta
            run.failure = "Requested transition was not observed"

        # A transaction retry must repeat only a pure merge. Preserve fields
        # outside the observation and refuse to overwrite a newer measurement.
        def apply(state: State) -> State:
            facts, references = separate(state)
            if not isinstance(facts, dict):
                raise ValueError("Invalid scene")
            if not matches(facts, before) and not matches(facts, after):
                raise ValueError("Concurrent scene update")
            for key in after.keys() - before.keys():
                if key in facts and not matches(facts, {key: after[key]}):
                    raise ValueError("Concurrent update to an unobserved field")
            # Restore graph handles on an independent value. A managed
            # retry must see exactly the same semantic evidence.
            updated = {**facts, **deepcopy(after)}
            restore(updated, references)
            return updated

        try:
            _, saved = client.update_current_state(
                apply, source="executor", execution_id=execution_id
            )
            if saved is None:
                raise ValueError("Observation was not stored")
            planner.update_state(saved)
        except Exception:
            logger.exception("Could not save observation for %s", execution_id)
            run.warning = (
                "Scene persistence uncertain. Inspect the scene before retrying."
            )
            break
        if not consistent:
            run.failure = "Observed action or scene differs from the decision"
            break
        try:
            memory.observe(
                observed,
                source="executor",
                execution_id=execution_id,
                decision=decision,
                pending=tuple(decisions[offset + 1 :]) if not attained else (),
            )
        except Exception:
            logger.exception(
                "Could not retain committed observation for %s", execution_id
            )
            run.warning = "Memory write uncertain. Inspect state before retrying."
            break
        if not attained:
            break
    return run
