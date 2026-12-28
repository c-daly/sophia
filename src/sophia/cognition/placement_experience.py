"""Recall observed action consequences from Sophia's continuing Cliste life."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

import torch
from pydantic import BaseModel, ConfigDict, ValidationError

from sophia.cognition.experience import WIDTH, Experience, ExperienceKind
from sophia.cognition.experience_content import content_cue
from sophia.cognition.experience_service import ExperienceCoordinator
from sophia.planner.tabletop import Binding, Pose, State, Step


class Effect(BaseModel):
    """Store roles and observations. Concrete handles stay in the executor."""

    model_config = ConfigDict(extra="forbid", strict=True)
    before: Pose
    action: Literal["MOVE", "GRASP", "RELEASE"]
    participant: Literal["block", "bin"]
    after: Pose


def _cue(relations: dict[str, Any]) -> torch.Tensor:
    return content_cue({"after": relations}, WIDTH).unsqueeze(0)


class PlacementExperience:
    """Work from an imagined relation back to the observed present."""

    def __init__(self, memory: ExperienceCoordinator) -> None:
        self.memory = memory

    def observe(
        self,
        binding: Binding,
        before: State,
        step: Step,
        after: State,
        *,
        execution_id: str,
        source: str,
    ) -> None:
        """Admit a witnessed change after a successful command, never a prediction."""
        start, end = binding.observe(before), binding.observe(after)
        if start is None or end is None or start == end:
            return
        verb, role = binding.command(step)
        effect = Effect.model_validate(
            {"before": start, "action": verb, "participant": role, "after": end}
        )
        cues = _cue(asdict(end))
        if end.inside:
            cues = torch.cat((cues, _cue({"inside": True})))
        event = Experience(
            life_id=self.memory.life_id,
            event_id=uuid4().hex,
            conversation_id=execution_id,
            request_id=execution_id,
            kind=ExperienceKind.OBSERVATION,
            source=source,
            role="placement_effect",
            occurred_at=datetime.now(timezone.utc),
            content_json=effect.model_dump_json(),
        )
        self.memory.admit(event, cues)

    def _predecessors(self, wanted: Pose | None) -> list[Effect]:
        relations = asdict(wanted) if wanted else {"inside": True}
        effects = []
        for found in self.memory.recall(_cue(relations)):
            event = found.experience
            if (
                event.kind != ExperienceKind.OBSERVATION
                or event.role != "placement_effect"
            ):
                continue
            try:
                effect = Effect.model_validate_json(event.content_json)
            except ValidationError:
                continue
            # Associations suggest possibilities. Check the decoded consequence.
            if all(
                getattr(effect.after, key) == value for key, value in relations.items()
            ):
                effects.append(effect)
        return effects

    def routes(self) -> dict[Pose, list[tuple[str, str]]]:
        """Find shortest witnessed paths, independent of episode order and identity."""
        routes: dict[Pose, list[tuple[str, str]]] = {}
        frontier: deque[Pose | None] = deque([None])
        while frontier:
            wanted = frontier.popleft()
            suffix = routes[wanted] if wanted is not None else []
            for effect in self._predecessors(wanted):
                if effect.before.inside or effect.before in routes:
                    continue
                routes[effect.before] = [(effect.action, effect.participant), *suffix]
                frontier.append(effect.before)
        return routes
