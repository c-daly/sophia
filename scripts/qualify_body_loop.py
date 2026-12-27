"""Run a bounded range-goal experiment against an operator-provided Talos body.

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

from sophia.cognition.body_experience import BodyEffectLoop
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
            options = candidates(body.describe())
            report("interface", body.describe())
            report("initial_observation", body.observe())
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
    asyncio.run(run(parser.parse_args()))
