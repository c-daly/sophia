"""Ground placement goals and commands in the pick-and-place scene."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterator, Literal

from sophia.knowledge_graph.graph import KnowledgeGraph

State = dict[str, Any]
Step = dict[str, Any]


@dataclass(frozen=True)
class Pose:
    """Observable relations relative to one block and one bin."""

    at: Literal["block", "bin", "away"]
    holding: bool
    inside: bool


@dataclass(frozen=True)
class Binding:
    block: str
    bin: str

    def observe(self, state: State) -> Pose | None:
        arm = state.get("gripper", {})
        item = state.get(self.block)
        if not isinstance(item, dict) or not isinstance(arm, dict):
            return None
        held = arm.get("holding")
        if (
            item.get("location") == self.bin
            and not item.get("grasped")
            and held not in (None, self.block)
        ):
            return Pose("away", False, True)
        if any(
            key != self.block
            and isinstance(value, dict)
            and value.get("grasped") is True
            for key, value in state.items()
        ):
            return None
        if held not in (None, self.block):
            return None
        holding = held == self.block
        if "holding" not in arm and item.get("grasped") is True:
            # Older scene snapshots only carry the object-side observation.
            holding = True
        if item.get("grasped", False) != holding:
            return None
        position = arm.get("position")
        at: Literal["block", "bin", "away"] = "away"
        if position == self.bin:
            at = "bin"
        elif holding or position == self.block:
            at = "block"
        return Pose(at, holding, not holding and item.get("location") == self.bin)

    def action(self, verb: str, role: str) -> Step:
        target = self.block if role == "block" else self.bin
        prefix = "move_to" if verb == "MOVE" else verb.lower()
        return {
            "id": f"{prefix}_{target}",
            "name": f"{prefix.replace('_', ' ').title()} {target.replace('_', ' ').title()}",
            "type": "action",
            "action_type": verb,
            "target": target,
        }

    @staticmethod
    def accepts(verb: str, role: str) -> bool:
        return (role == "block" and verb in ("MOVE", "GRASP", "RELEASE")) or (
            role == "bin" and verb == "MOVE"
        )

    def command(self, step: Step) -> tuple[str, str]:
        verb, target = step["action_type"], step["target"]
        role = {self.block: "block", self.bin: "bin"}.get(target)
        if role is None or not self.accepts(verb, role):
            raise ValueError("Unsupported placement command")
        return verb, role


@dataclass(frozen=True)
class Placement:
    """Omitting a color leaves that participant unconstrained."""

    block_color: str | None
    bin_color: str | None

    @property
    def desired(self) -> State:
        """Color constrains binding. The desired relation is otherwise partial."""
        return {"inside": True}

    @classmethod
    def parse(cls, goal: State) -> Placement | None:
        target = goal.get("target_state")
        # Apollo supplies an empty identifier on the command and goal surfaces.
        if target in (None, "", "user_goal", "user_command"):
            description = goal.get("description")
            if not isinstance(description, str):
                return None
            words = " ".join(description.lower().split())
            match = re.fullmatch(
                r"(?:put |place |move )?(?:(?:the|a|any) )?(?:([a-z]+) )?block "
                r"(?:in|into) (?:(?:the|a|any) )?(?:([a-z]+) )?bin[.]?",
                words,
            )
        elif isinstance(target, str):
            match = re.fullmatch(r"(?:([a-z]+)_)?block_in_(?:([a-z]+)_)?bin", target)
        else:
            return None
        if not match:
            return None
        return cls(match[1], match[2])

    def bindings(self, state: State, kg: KnowledgeGraph) -> Iterator[Binding]:
        """Use observed participants, with graph properties for the original scene."""
        blocks, bins = [], []
        has_container = False
        graph_scene = False
        for name, value in state.items():
            if not isinstance(value, dict):
                continue
            node = kg.get_node(name)
            props = {**(node.properties if node else {}), **value}
            if node and node.properties.get("object_type") == "block":
                graph_scene = True
            if props.get("object_type") == "block" and (
                not self.block_color or props.get("color") == self.block_color
            ):
                blocks.append(name)
            if props.get("location_type") == "container":
                has_container = True
                if not self.bin_color or props.get("color") == self.bin_color:
                    bins.append(name)
        # The original fixture lists the destination in the graph only.
        if (
            graph_scene
            and not has_container
            and "bin" not in state
            and (node := kg.get_node("bin"))
        ):
            if node.properties.get("location_type") == "container" and (
                not self.bin_color or node.properties.get("color") == self.bin_color
            ):
                bins.append("bin")
        for block in sorted(blocks):
            for destination in sorted(bins):
                if block != destination:
                    yield Binding(block, destination)


def reachable(state: State, target: str) -> bool:
    entity = state.get(target, {})
    return isinstance(entity, dict) and entity.get("reachable", True) is True


def simulate_step(state: State, binding: Binding, step: Step) -> None:
    """Apply a single simulator command in place. No access to the goal or recall."""
    verb, role = binding.command(step)
    pose = binding.observe(state)
    # A held block travels with the gripper. Release depends on the
    # destination, even when the original pickup point is out of reach.
    destination = binding.bin if verb == "RELEASE" else step["target"]
    if pose is None or not reachable(state, destination):
        raise ValueError("Inconsistent gripper or unreachable target")
    arm = state.setdefault("gripper", {"position": "home", "holding": None})
    block = state[binding.block]
    if verb == "MOVE":
        if role == "block" and pose.holding:
            raise ValueError("Cannot approach a held block")
        if pose.holding:
            arm["holding"] = binding.block
        arm["position"] = step["target"]
    elif verb == "GRASP":
        if (
            pose.at != "block"
            or pose.holding
            or block.get("graspable", True) is not True
        ):
            raise ValueError("Grasp failed")
        arm["holding"] = binding.block
        block.update(grasped=True, location="gripper")
    elif verb == "RELEASE":
        if not pose.holding or pose.at != "bin":
            raise ValueError("Release requires a held block over a bin")
        block.update(location=arm["position"], grasped=False)
        arm["holding"] = None
