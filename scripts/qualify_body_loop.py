"""Run a bounded range-goal or direct-control check on an operator-provided body.

With Sophia's own dependencies installed, set PYTHONPATH to the selected Talos
checkout's src directory (and Sophia's src if running from a source checkout).
The Talos revision must provide talos.embodiment.bounded_session. The workspace
scripts/qualify-skala-body-loop.sh runner supplies both source paths explicitly
and manages the disposable simulator and memory database.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from statistics import mean
import time
from typing import Any
from uuid import uuid4

from neo4j import GraphDatabase
import torch

from sophia.cognition.body_experience import BodyEffectLoop, action_cue
from sophia.cognition.experience_service import ExperienceService

START = time.monotonic()


def report(kind: str, value: Any) -> None:
    print(
        json.dumps(
            {"kind": kind, "wall_elapsed_s": time.monotonic() - START, "value": value},
            allow_nan=False,
        ),
        flush=True,
    )


def candidates(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    pulse = next(a for a in manifest["actuators"] if a["name"] == "track_pulse")
    speed = (
        min(
            pulse["high"][0],
            pulse["high"][1],
            -pulse["low"][0],
            -pulse["low"][1],
            pulse["constraints"]["mean_speed_max"],
        )
        / 2
    )
    duration = min(0.6, pulse["high"][2])
    if speed <= 0 or duration < pulse["low"][2]:
        raise ValueError("body cannot support the prescribed exploration")
    return [{"track_pulse": [sign * speed, sign * speed, duration]} for sign in (1, -1)]


def baseline(
    options: list[dict[str, Any]], samples: list[dict[str, Any]], direction: int
) -> dict[str, Any] | None:
    """Matched direct lookup of the very same measured effects."""
    estimates = []
    for command in options:
        effects = [
            sample["effect"]
            for sample in samples
            if sample["command"] == command and sample["status"] == "observed"
        ]
        if effects and direction * mean(effects) > 0:
            estimates.append({"command": command, "effect": mean(effects)})
    return max(estimates, key=lambda item: direction * item["effect"], default=None)


def direct_controls(loop: BodyEffectLoop, recall_only: bool) -> None:
    """Exercise an explicitly supplied sequence. No learned choice is scored."""
    commands = [
        {"left_track": [0.04], "right_track": [0.09]},
        {"right_track": [0.04]},
        {"camera_pan": [0.24], "camera_tilt": [-0.12]},
        {"left_track": [0.09]},
        {"left_track": [0.0], "right_track": [0.0]},
        {"camera_pan": [0.0], "camera_tilt": [0.0]},
    ]
    if any(not command.keys() <= loop.setpoints.keys() for command in commands):
        raise ValueError("expected independent track and camera setpoints")
    # Finish all checks before starting a drive lease. The movement run
    # should spend its time acting and retaining feedback, not probing cues.
    for command in commands:
        recalled = []
        for item in loop.memory.recall(action_cue(loop.interface, command)):
            event = item.experience
            content = event.content
            if (
                event.role == "body_action_result"
                and isinstance(content, dict)
                and content.get("command") == command
            ):
                recalled.append({**content, "event_id": event.event_id})
        if recall_only:
            if len(recalled) != 1:
                raise RuntimeError("expected one retained interval per command")
            report("restored_interval", recalled[0])
            continue
        if recalled:
            raise RuntimeError("use a fresh life for the direct-control check")
    if recall_only:
        return
    for command in commands:
        result = loop.execute(command, decision={"exploration": True})
        report("interval", result)
        if result["status"] != "observed" or result["effect"] is not None:
            raise RuntimeError(
                "expected live feedback without a settled range estimate"
            )
        report("next_observation", loop.body.observe())


async def run(args: argparse.Namespace) -> None:
    from talos.embodiment.bounded_session import BoundedBodySession

    torch.set_num_threads(2)
    with GraphDatabase.driver(
        args.neo4j_uri, auth=(args.neo4j_user, os.environ["NEO4J_PASSWORD"])
    ) as driver:
        memory = await ExperienceService.start(driver, args.database, args.life_id)
        body = None
        try:
            body = BoundedBodySession(args.host, args.port)
            loop = BodyEffectLoop(memory.coordinator, body)
            report("interface", body.describe())
            report("initial_observation", body.observe())
            if args.direct:
                direct_controls(loop, args.recall_only)
                return
            options = candidates(body.describe())
            if args.recall_only:
                report(
                    "restored_predictions", [loop.predict(option) for option in options]
                )
                return
            report("before_experience", [loop.predict(option) for option in options])
            for direction in (1, -1):
                if loop.choose(options, direction) is not None:
                    raise RuntimeError(
                        "qualification requires a fresh experiential life"
                    )
            samples = []
            for index in (0, 1, 1, 0):
                result = loop.execute(options[index], decision={"exploration": True})
                report("exploration", result)
                samples.append(result)
                if result["status"] != "observed":
                    raise RuntimeError("exploratory action lacks confirmed feedback")
            goals_met = 0
            for direction in (1, -1):
                decision = loop.choose(options, direction)
                report(
                    "decision",
                    {
                        "direction": direction,
                        "recalled": decision,
                        "direct_lookup": baseline(options, samples, direction),
                    },
                )
                if decision is None:
                    continue
                result = loop.execute(
                    decision["command"], decision={**decision, "direction": direction}
                )
                goal_met = (
                    result["status"] == "observed" and direction * result["effect"] > 0
                )
                goals_met += int(goal_met)
                report(
                    "held_out_action",
                    {
                        **result,
                        "direction": direction,
                        "goal_met": goal_met,
                    },
                )
                if result["status"] != "observed":
                    raise RuntimeError("selected action lacks confirmed feedback")
                samples.append(result)
            report("goals_met", {"met": goals_met, "total": 2})
            if goals_met != 2:
                raise RuntimeError(
                    "the body-effect qualification did not meet both goals"
                )
        finally:
            try:
                if body is not None:
                    body.close()
            finally:
                await memory.close()
                report("closed", args.life_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, default=18821)
    parser.add_argument("--neo4j-uri", required=True)
    parser.add_argument("--neo4j-user", default="neo4j")
    parser.add_argument("--database", default="neo4j")
    parser.add_argument("--life-id", default="body-" + uuid4().hex)
    parser.add_argument("--recall-only", action="store_true")
    parser.add_argument(
        "--direct",
        action="store_true",
        help="exercise held track speeds, live camera changes and braking in simulation",
    )
    asyncio.run(run(parser.parse_args()))
