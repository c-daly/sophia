"""Planning component for cognitive task planning."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, List, Dict, Any, Optional

from sophia.planner.tabletop import (
    Binding,
    Placement,
    Pose,
    State,
    Step,
    reachable,
    simulate_step,
)

if TYPE_CHECKING:
    from sophia.cognition.goal_recall import Effect, GoalRecall, Route

from sophia.knowledge_graph.graph import KnowledgeGraph
from sophia.knowledge_graph.node import Node


@dataclass
class Proposal:
    """Keep execution bindings in Sophia, outside the public step format."""

    steps: list[Step]
    binding: Binding | None = None
    method: str = "graph"
    decisions: list[State] = field(default_factory=list)


class Planner:
    """Planner manages cognitive task planning and goal decomposition.

    The Planner is responsible for breaking down high-level goals into
    actionable steps and managing the planning process.
    """

    def __init__(
        self,
        knowledge_graph: Optional[KnowledgeGraph] = None,
        *,
        experience: GoalRecall | None = None,
    ) -> None:
        """Initialize the planner.

        Args:
            knowledge_graph: Optional knowledge graph for planning
            experience: Observed effects in the continuing life, when available.
        """
        self._goals: List[Dict[str, Any]] = []
        self._kg = knowledge_graph or KnowledgeGraph()
        self.experience = experience
        self._current_state: Dict[str, Any] = {}

    @property
    def knowledge_graph(self) -> KnowledgeGraph:
        return self._kg

    def add_goal(self, goal: Dict[str, Any]) -> None:
        """Add a goal to the planning queue.

        Args:
            goal: A dictionary representing the goal
        """
        self._goals.append(goal)

    def get_goals(self) -> List[Dict[str, Any]]:
        """Get all current goals.

        Returns:
            List of goals
        """
        return self._goals.copy()

    def clear_goals(self) -> None:
        """Clear all goals from the planner."""
        self._goals.clear()

    def has_goals(self) -> bool:
        """Check if there are any active goals.

        Returns:
            True if there are goals, False otherwise
        """
        return len(self._goals) > 0

    def plan(self, goal: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Return executable steps through the original planning interface."""
        if not self._current_state:
            return self._graph_plan(goal)
        return self.propose(goal, self._current_state).steps

    def propose(self, goal: State, state: State) -> Proposal:
        """Ground a requested outcome in the available scene or graph."""
        target = goal.get("target_state")
        if isinstance(target, dict) and target and state:
            recalled = self._recall_graph_actions(state, target)
            if recalled is not None:
                return recalled
        placement = Placement.parse(goal)
        if placement is None:
            if isinstance(target, dict) and target:
                return Proposal([], method="unavailable")
            return Proposal(self._graph_plan(goal))
        starts = {}
        for pair in placement.bindings(state, self._kg):
            pose = pair.observe(state)
            if pose is None:
                continue
            if pose.inside:
                return Proposal([], pair, "satisfied")
            if reachable(state, pair.bin) and (
                pose.holding
                or (
                    reachable(state, pair.block)
                    and state[pair.block].get("graspable", True) is True
                )
            ):
                starts[pair] = pose

        if not starts:
            return Proposal([], method="unavailable")
        if self.experience is not None and self.experience.memory.available:
            from sophia.cognition.placement_experience import supported

            # Equivalent poses ask the same question, regardless of scene handles.
            routes: dict[Pose, Route | None] = {}
            candidates = []
            for pair, start in starts.items():
                if start not in routes:
                    routes[start] = self.experience.plan(
                        asdict(start),
                        placement.desired,
                        allowed=supported,
                    )
                route = routes[start]
                if not route or not route.steps:
                    continue
                commands = [
                    pair.action(choice.effect.action, choice.effect.participant)
                    for choice in route.steps
                ]
                candidates.append((pair, commands, route))
            if candidates:
                pair, commands, route = max(
                    candidates, key=lambda c: (c[2].utility, -len(c[1]))
                )
                return Proposal(
                    commands,
                    pair,
                    "recall",
                    [decision.model_dump(mode="json") for decision in route.steps],
                )

        # A known graph procedure can supply an initial demonstration. Never
        # relabel its steps to fill gaps in experience for an unseen goal.
        graph_steps = self._graph_plan(goal)
        for pair in starts:
            if {step["target"] for step in graph_steps} != {pair.block, pair.bin}:
                continue
            # A saved graph path may already be partially completed. Check
            # suffixes on a private copy before proposing any real commands.
            for index in range(len(graph_steps) - 1, -1, -1):
                trial = deepcopy(state)
                try:
                    for action in graph_steps[index:]:
                        simulate_step(trial, pair, action)
                except ValueError:
                    continue
                result = pair.observe(trial)
                if result and result.inside:
                    return Proposal(graph_steps[index:], pair)
        return Proposal([], method="unavailable")

    def _recall_graph_actions(self, state: State, target: State) -> Proposal | None:
        """Bind a remembered semantic role only when there is one concrete capability."""
        if self.experience is None or not self.experience.memory.available:
            return None
        actions: dict[tuple[str, str], list[Node]] = {}
        for node in self._kg._nodes.values():
            verb = node.properties.get("action_type")
            role = node.properties.get("participant")
            if (
                node.type == "action"
                and isinstance(verb, str)
                and isinstance(role, str)
                and verb
                and role
            ):
                actions.setdefault((verb, role), []).append(node)
        if not actions:
            return None

        def supported(effect: Effect) -> bool:
            return len(actions.get((effect.action, effect.participant), [])) == 1

        route = self.experience.plan(state, target, allowed=supported)
        if route is None:
            return None
        commands = [
            self._action_step(
                actions[(decision.effect.action, decision.effect.participant)][0]
            )
            for decision in route.steps
        ]
        return Proposal(
            commands,
            method="recall" if commands else "satisfied",
            decisions=[choice.model_dump(mode="json") for choice in route.steps],
        )

    def _graph_plan(self, goal: State) -> list[Step]:
        """Trace the original graph for an explicitly supported goal."""
        plan_steps: List[Dict[str, Any]] = []

        # Find goal node in knowledge graph
        target_state = goal.get("target_state", "")

        # Backward chain from goal to find required actions
        # Find the action that achieves the goal state
        for node_id in self._kg._nodes.keys():
            node = self._kg.get_node(node_id)
            if node and node.type == "action":
                # Check if this action achieves the goal
                edges = self._kg.get_edges_from(node_id)
                for edge in edges:
                    if (
                        edge.relation.upper() == "ACHIEVES"
                        and edge.properties.get("state") == target_state
                    ):
                        # Found the final action, now trace back prerequisites
                        plan_steps = self._trace_prerequisites(node_id)
                        break
                if plan_steps:
                    break

        return plan_steps

    def _trace_prerequisites(self, action_id: str) -> List[Dict[str, Any]]:
        """Return prerequisites in execution order, or no plan for a cycle."""
        # Preserve the original node insertion order even when edges were added
        # in a different order. Only the chosen action's ancestors must be acyclic.
        parents: dict[str, list[str]] = {}
        for source in self._kg._nodes:
            for edge in self._kg.get_edges_from(source):
                if edge.relation.upper() == "ENABLES":
                    parents.setdefault(edge.target, []).append(source)

        plan: list[Step] = []
        active: set[str] = set()
        complete: set[str] = set()
        pending = [(action_id, False)]

        while pending:
            current, leaving = pending.pop()
            if leaving:
                active.remove(current)
                complete.add(current)
                node = self._kg.get_node(current)
                if node:
                    plan.append(self._action_step(node))
                continue

            if current in complete:
                continue  # A shared prerequisite has already run.
            if current in active:
                return []  # Discard even a valid prefix and try the next achiever.

            active.add(current)
            pending.append((current, True))
            for parent in reversed(parents.get(current, [])):
                pending.append((parent, False))

        return plan

    @staticmethod
    def _action_step(node: Node) -> Step:
        return {
            "id": node.uuid,
            "name": node.properties.get("name", node.uuid),
            "type": node.type,
            "action_type": node.properties.get("action_type", node.type),
            "target": node.properties.get("target", ""),
        }

    def get_state(self) -> Dict[str, Any]:
        """Get the current state tracked by the planner.

        Returns:
            Current state dictionary
        """
        return self._current_state.copy()

    def update_state(self, updates: Dict[str, Any]) -> None:
        """Update the current state.

        Args:
            updates: Dictionary of state updates to apply
        """
        self._current_state.update(updates)
