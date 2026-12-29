"""One question for a requested future state and every recalled intermediate."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import uuid4

import torch
from cliste.core.credit import ranked
from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from sophia.cognition.experience import (
    WIDTH,
    Experience,
    ExperienceKind,
    canonical_json,
)
from sophia.cognition.experience_content import content_cue
from sophia.cognition.experience_service import ExperienceCoordinator
from sophia.cognition.goal_evaluation import (
    JudgmentHistory,
    Oracle,
    Appraisal,
    Facts,
    matches,
    material,
)


class Effect(BaseModel):
    """A single observed transition. Actions and participants are semantic roles."""

    model_config = ConfigDict(extra="forbid", strict=True)
    before: dict[str, JsonValue]
    action: str
    participant: str
    after: dict[str, JsonValue]


def _cue(state: Facts) -> torch.Tensor:
    return content_cue({"after": state}, WIDTH)[None]


class Choice(BaseModel):
    """Keep both pre-dispatch judgments attached to their actual command."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    effect: Effect
    action: Appraisal
    adoption: Appraisal | None

    @property
    def utility(self) -> int:
        # The live choice is to adopt a prerequisite or act now. The forecast
        # for the later command belongs to its own scene and goal.
        return (self.adoption or self.action).value


@dataclass(frozen=True)
class Route:
    steps: tuple[Choice, ...] = ()

    @property
    def utility(self) -> int:
        """Evaluate the decisions on this frame, keeping local credit local."""
        if not self.steps:
            return 0
        return self.steps[-1].utility


class GoalRecall:
    """Ask Cliste about witnessed changes. A proposal never authorizes execution."""

    def __init__(
        self,
        memory: ExperienceCoordinator,
        *,
        seed: int = 0,
        oracle: Oracle | None = None,
        frozen: bool = False,
    ) -> None:
        self.memory = memory
        self._seed = seed
        self.critic = JudgmentHistory(memory, seed=seed, oracle=oracle, frozen=frozen)

    def observe(
        self,
        effect: Effect,
        *,
        execution_id: str,
        source: str,
        decision: Facts | None = None,
        succeeded: bool = True,
        pending: tuple[Facts, ...] = (),
    ) -> None:
        """Follow up a command after dispatch, once its outcome has committed."""
        if succeeded:
            self.record(effect, execution_id=execution_id, source=source)
        if decision is None:
            return
        chosen = Choice.model_validate(decision)
        # An out-of-order command or changed scene did not follow this advice.
        if (
            not matches(material(effect.before), chosen.effect.before)
            or chosen.effect.action != effect.action
            or chosen.effect.participant != effect.participant
        ):
            return
        self.critic.review(chosen.action, effect.after, execution_id=execution_id)
        # This command closes its frame. Judge adopting its prerequisite now,
        # after seeing what it accomplished for the parent.
        if chosen.adoption is not None:
            self.critic.review(chosen.adoption, effect.after, execution_id=execution_id)

        # Adoptions are made going down the stack, though stored with the
        # later commands. A terminal failure closes all outstanding frames.
        for item in pending:
            adoption = Choice.model_validate(item).adoption
            if adoption is not None:
                self.critic.review(adoption, effect.after, execution_id=execution_id)

    def record(self, effect: Effect, *, execution_id: str, source: str) -> None:
        before, after = material(effect.before), material(effect.after)
        if canonical_json(before) == canonical_json(after):
            return
        content = effect.model_copy(update={"before": before, "after": after})
        # Whole endpoints support full questions and the earlier journal codec.
        # Individual relations allow any participant's attributes to be omitted.
        cues = [_cue(after)]
        if len(after) > 1:
            cues.extend(_cue({field: value}) for field, value in after.items())
        event = Experience(
            life_id=self.memory.life_id,
            event_id=uuid4().hex,
            conversation_id=execution_id,
            request_id=execution_id,
            kind=ExperienceKind.OBSERVATION,
            source=source,
            role="action_effect",
            occurred_at=datetime.now(timezone.utc),
            content_json=content.model_dump_json(),
        )
        self.memory.admit(event, torch.cat(cues))

    def _goal(self, here: Facts, wanted: Facts, request: str) -> Facts:
        thought = Experience(
            life_id=self.memory.life_id,
            event_id=uuid4().hex,
            conversation_id=request,
            request_id=request,
            kind=ExperienceKind.THOUGHT,
            source="sophia",
            role="desired_state",
            occurred_at=datetime.now(timezone.utc),
            content_json=canonical_json(wanted),
        )
        need = content_cue({"need": {"from": here, "toward": wanted}}, WIDTH)
        retained = self.memory.goal(thought, need)
        desired = retained.experience.content
        if not isinstance(desired, dict):
            raise ValueError("invalid retained goal")
        return desired

    def _predecessors(self, wanted: Facts) -> Iterator[Effect]:
        # The cue is a retrieval hint. Check every requested relation against
        # the recalled outcome, including those omitted from a partial cue.
        cues = [_cue(wanted)]
        if len(wanted) > 1:
            key = min(wanted)
            cues.append(_cue({key: wanted[key]}))
        seen: set[str] = set()
        for answer in (item for cue in cues for item in self.memory.recall(cue)):
            event = answer.experience
            if event.kind != ExperienceKind.OBSERVATION or event.role not in (
                "action_effect",
                "placement_effect",
            ):
                continue
            try:
                effect = Effect.model_validate_json(event.content_json)
            except ValidationError:
                continue
            if not effect.before or not matches(effect.after, wanted):
                continue
            signature = canonical_json(effect.model_dump(mode="json"))
            if signature not in seen:
                seen.add(signature)
                yield effect

    def plan(
        self,
        present: Facts,
        desired: Facts,
        *,
        allowed: Callable[[Effect], bool],
        budget: int = 64,
    ) -> Route | None:
        """Ask for the means to each recalled prerequisite on its own terms.

        The parent evaluates choosing the intermediate. A child sees only the
        current state and its own desired state. Each state gets at most one
        question per search, including cycles.
        """
        if budget < 1:
            return None
        try:
            here = material(present)
            target = material(desired)
        except ValueError:
            # A reference alone supplies no facts to ask about.
            return None
        request = uuid4().hex
        # A failed branch has exhausted its alternatives. Revisiting it by a
        # different prefix cannot establish a new connection to this same scene.
        queried: set[str] = set()

        def solve(wanted: Facts) -> Route | None:
            key = canonical_json(wanted)
            if key in queried or len(queried) >= budget:
                return None
            queried.add(key)
            goal = self._goal(here, wanted, request)
            if matches(here, goal):
                return Route()

            def command(effect: Effect) -> Facts:
                return {"action": effect.action, "participant": effect.participant}

            def value(effect: Effect) -> int:
                if matches(here, effect.before):
                    return self.critic.action_value(
                        effect.before, goal, command(effect)
                    )
                return self.critic.action_value(here, goal, {"wanted": effect.before})

            options = [
                e
                for e in self._predecessors(goal)
                if allowed(e) and not matches(e.before, goal)
            ]
            for effect in ranked(options, value, seed=self._seed):
                prefix = Route()
                adoption = None
                if not matches(here, effect.before):
                    child = solve(effect.before)
                    if child is None:
                        continue
                    prefix = child
                    adoption = self.critic.judge(here, goal, {"wanted": effect.before})
                move = self.critic.judge(effect.before, goal, command(effect))
                chosen = Choice(effect=effect, action=move, adoption=adoption)
                return Route((*prefix.steps, chosen))
            return None

        return solve(target)
