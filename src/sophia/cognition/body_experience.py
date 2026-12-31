"""A bounded exploratory body loop using Sophia's continuing experience."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from itertools import chain
import logging
import math
from statistics import mean
from typing import Any, Protocol
from uuid import uuid4

import torch

from sophia.cognition.body_identity import BodyIdentity
from sophia.cognition.experience import (
    LEGACY_CODEC_VERSION,
    WIDTH,
    Experience,
    ExperienceKind,
    canonical_json,
)
from sophia.cognition.experience_content import content_cue, separate
from sophia.cognition.experience_service import ExperienceCoordinator

logger = logging.getLogger(__name__)


class BodySession(Protocol):
    """The discovered body interface; lifecycle management belongs to its operator."""

    def describe(self) -> dict[str, Any]: ...
    def observe(self) -> dict[str, Any]: ...
    def execute(self, command: dict[str, Any]) -> dict[str, Any]: ...
    def close(self) -> None: ...


def action_cue(interface: dict[str, Any], command: dict[str, Any]) -> torch.Tensor:
    """Use the experienced interface and command as the action cue."""
    return content_cue({"interface": interface, "command": command}, WIDTH)[None]


def _legacy_action_cue(
    interface: dict[str, Any], command: dict[str, Any]
) -> torch.Tensor:
    """Read-only lookup for cues retained by the original journal codec."""
    digest = hashlib.sha256(
        canonical_json({"interface": interface, "command": command}).encode()
    ).digest()
    generator = torch.Generator(device="cpu").manual_seed(
        int.from_bytes(digest[:8], "big")
    )
    phase = torch.rand(WIDTH, generator=generator) * math.tau
    return torch.polar(torch.ones_like(phase), phase).unsqueeze(0)


class RangeAndSetpointEffects:
    """Interpret Skala-style feedback without making any action decisions."""

    def __init__(self, manifest: dict[str, Any]) -> None:
        sensors = {s["name"]: s for s in manifest["sensors"]}
        self.setpoints = {
            a["name"]: a["feedback"]
            for a in manifest["actuators"]
            if a.get("control") == "setpoint"
        }
        self.feedback_shapes = {
            name: sensors[name]["shape"] for name in self.setpoints.values()
        }
        self.front = [
            i
            for i, angle in enumerate(
                sensors.get("range_scan", {}).get("angles_rad", [])
            )
            if abs(math.remainder(angle, math.tau)) <= math.pi / 12
        ]
        if not self.front and not self.setpoints:
            raise ValueError("range sensor has no front-facing samples")

    def _range(self, observation: dict[str, Any]) -> float:
        scan = observation["observation"]["range_scan"]
        samples = [scan[i] for i in self.front]
        if any(
            isinstance(value, bool)
            or not isinstance(value, (float, int))
            or not math.isfinite(value)
            for value in samples
        ):
            raise ValueError("front range unavailable")
        return float(mean(samples))

    def measure(self, command: dict[str, Any], reply: dict[str, Any]) -> float | None:
        before = reply["before"]
        if not before["capture_time"] < reply["capture_time"]:
            raise ValueError("movement lacks fresh feedback")
        if self.setpoints.keys() & command.keys():
            # A live sample spans just part of a movement. Other axes may
            # still be moving under an earlier command, even after a stop.
            elapsed = reply.get("command_elapsed")
            if (
                not command.keys() <= self.setpoints.keys()
                or not isinstance(reply.get("settled"), bool)
                or isinstance(elapsed, bool)
                or not isinstance(elapsed, (int, float))
                or not math.isfinite(elapsed)
                or elapsed < 0
            ):
                raise ValueError("invalid setpoint interval")
            for sensor, shape in self.feedback_shapes.items():
                for sample in (before, reply):
                    values = sample["observation"][sensor]
                    if (
                        not isinstance(values, list)
                        or [len(values)] != shape
                        or not values
                        or any(
                            type(x) not in (float, int) or not math.isfinite(x)
                            for x in values
                        )
                    ):
                        raise ValueError(f"invalid feedback for {sensor}")
            return None
        if reply.get("settled") is not True or not self.front:
            raise ValueError("movement lacks fresh settled feedback")
        return self._range(reply) - self._range(before)


class BodyEffectLoop:
    """Retain measured body feedback and recall settled effects for a local range goal.

    Exploration opportunities and the desired sign of range change are supplied
    externally. The policy uses only the described interface and its experiences.
    """

    def __init__(self, memory: ExperienceCoordinator, body: BodySession) -> None:
        self.memory = memory
        self.body = body
        manifest = body.describe()
        self.identity = BodyIdentity.bind(manifest, memory.life_id)
        self.session_id = self.identity.session_id
        self.interface = {
            key: manifest[key] for key in ("sensors", "actuators", "clock")
        }
        self.effects = RangeAndSetpointEffects(manifest)
        self.setpoints = self.effects.setpoints
        self.active = True

    def _record(
        self,
        kind: ExperienceKind,
        role: str,
        request_id: str,
        content: dict[str, Any],
        *,
        related: tuple[str, ...] = (),
        cues: torch.Tensor | None = None,
    ) -> str:
        if self.identity.body_id is not None:
            content = {**content, "body_id": self.identity.body_id}
        event = Experience(
            life_id=self.memory.life_id,
            event_id=uuid4().hex,
            conversation_id=self.session_id,
            request_id=request_id,
            kind=kind,
            source="body" if kind == ExperienceKind.OBSERVATION else "sophia",
            role=role,
            occurred_at=datetime.now(timezone.utc),
            related_event_ids=related,
            content_json=canonical_json(content),
        )
        self.memory.admit(event, cues)
        return event.event_id

    def predict(self, command: dict[str, Any]) -> dict[str, Any]:
        """Recover actual action outcomes and the occurrences supporting a prediction."""
        samples = []
        events = []
        expected, _ = separate(command)
        current = self.memory.recall(action_cue(self.interface, command))
        # Replay retains the original bytes. Restrict the compatibility query
        # to historical records so a shared hit cannot count twice.
        historical = (
            item
            for item in self.memory.recall(_legacy_action_cue(self.interface, command))
            if item.receipt.codec_version == LEGACY_CODEC_VERSION
        )
        for decoded in chain(
            (
                item
                for item in current
                if item.receipt.codec_version != LEGACY_CODEC_VERSION
            ),
            historical,
        ):
            event = decoded.experience
            content = event.content
            if (
                event.role != "body_action_result"
                or not isinstance(content, dict)
                or separate(content.get("command"))[0] != expected
                or content.get("status") != "observed"
            ):
                continue
            effect = content.get("effect")
            if (
                isinstance(effect, (int, float))
                and not isinstance(effect, bool)
                and math.isfinite(effect)
            ):
                samples.append(effect)
                events.append(event.event_id)
        return {"effect": mean(samples) if samples else None, "events": events}

    def choose(
        self, candidates: list[dict[str, Any]], direction: int
    ) -> dict[str, Any] | None:
        """Choose a predicted range change in the requested direction, or abstain."""
        if direction not in (-1, 1):
            raise ValueError("expected a signed range goal")
        predictions = [
            {"command": command, **self.predict(command)} for command in candidates
        ]
        supported = [
            item
            for item in predictions
            if item["effect"] is not None and direction * item["effect"] > 0
        ]
        if not supported:
            return None
        return max(supported, key=lambda item: direction * item["effect"])

    def _release(self) -> str | None:
        self.active = False
        try:
            self.body.close()
        except Exception as exc:
            logger.exception("Body session cleanup failed")
            return str(exc)
        return None

    def execute(
        self, command: dict[str, Any], *, decision: dict[str, Any]
    ) -> dict[str, Any]:
        """Commit intent before dispatch and admit the actual observed result."""
        if not self.active:
            raise RuntimeError("body session requires operator recovery")
        request_id = uuid4().hex
        try:
            if (
                BodyIdentity.bind(self.body.describe(), self.memory.life_id)
                != self.identity
            ):
                raise ValueError("body session changed")
            self.memory.ensure_ready()
            intent = self._record(
                ExperienceKind.OUTPUT,
                "body_action_intent",
                request_id,
                {"command": command, "decision": decision},
                related=tuple(decision.get("events", ())),
            )
        except Exception:
            # The previous setpoint may still be driving the body.
            self._release()
            raise
        result: dict[str, Any] = {"command": command}
        try:
            feedback = self.body.execute(command)
            self.identity.check(feedback)
            self.identity.check(feedback["before"])
            canonical_json(feedback)
            result["feedback"] = feedback
            result.update(
                status="observed", effect=self.effects.measure(command, feedback)
            )
        except Exception as exc:
            result.update(status="uncertain", reason=str(exc), effect=None)
            close_error = self._release()
            if close_error is not None:
                result["close_error"] = close_error
        try:
            event_id = self._record(
                (
                    ExperienceKind.OBSERVATION
                    if result["status"] == "observed"
                    else ExperienceKind.PROCESSING_RESULT
                ),
                "body_action_result",
                request_id,
                result,
                related=(intent,),
                cues=action_cue(self.interface, command),
            )
        except Exception:
            self._release()
            raise
        return {**result, "event_id": event_id}
