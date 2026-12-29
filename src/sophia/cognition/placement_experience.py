"""Translate between simulator commands and ordinary witnessed changes."""

from __future__ import annotations

from dataclasses import asdict

from pydantic import TypeAdapter, ValidationError

from sophia.cognition.goal_evaluation import Appraisal
from sophia.cognition.goal_recall import Effect, GoalRecall
from sophia.planner.tabletop import Binding, Pose, State, Step

_pose = TypeAdapter(Pose)


def supported(effect: Effect) -> bool:
    try:
        start = _pose.validate_python(effect.before)
        end = _pose.validate_python(effect.after)
    except ValidationError:
        return False
    # Validate the exact observation schema and semantic command roles.
    if asdict(start) != effect.before or asdict(end) != effect.after or start.inside:
        return False
    return Binding.accepts(effect.action, effect.participant)


def observe(
    experience: GoalRecall,
    binding: Binding,
    before: State,
    step: Step,
    after: State,
    *,
    execution_id: str,
    source: str,
    decision: State | None = None,
    succeeded: bool = True,
    adoptions: tuple[Appraisal, ...] = (),
) -> None:
    """Observe once after commit. An attempted command may leave the scene unchanged."""
    start, end = binding.observe(before), binding.observe(after)
    if start is None or end is None:
        return
    verb, role = binding.command(step)
    effect = Effect(
        before=asdict(start), action=verb, participant=role, after=asdict(end)
    )
    experience.observe(
        effect,
        source=source,
        execution_id=execution_id,
        decision=decision,
        succeeded=succeeded,
        adoptions=adoptions,
    )
