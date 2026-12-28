"""Planning component for cognitive task planning."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Dict, Any, Optional

from sophia.planner.tabletop import (
    Binding,
    Placement,
    State,
    Step,
    reachable,
    simulate_step,
)

if TYPE_CHECKING:
    from sophia.cognition.placement_experience import PlacementExperience

from sophia.knowledge_graph.graph import KnowledgeGraph


@dataclass
class Proposal:
    """Keep execution bindings in Sophia, outside the public step format."""

    steps: list[Step]
    binding: Binding | None = None
    method: str = "graph"


class Planner:
    """Planner manages cognitive task planning and goal decomposition.

    The Planner is responsible for breaking down high-level goals into
    actionable steps and managing the planning process.
    """

    def __init__(
        self,
        knowledge_graph: Optional[KnowledgeGraph] = None,
        *,
        experience: PlacementExperience | None = None,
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
        """Bind a placement to one consistent scene. Keep other graph goals intact."""
        placement = Placement.parse(goal)
        if placement is None:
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
            routes = self.experience.routes()
            choices = [
                (pair, routes[start])
                for pair, start in starts.items()
                if start in routes
            ]
            if choices:
                pair, commands = min(choices, key=lambda choice: len(choice[1]))
                return Proposal(
                    [pair.action(verb, role) for verb, role in commands], pair, "recall"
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
        """Trace prerequisites for an action using backward chaining.

        Args:
            action_id: ID of the action to trace

        Returns:
            Ordered list of actions leading to the target action
        """
        plan: List[Dict[str, Any]] = []
        visited = set()

        def trace(current_id: str) -> None:
            if current_id in visited:
                return
            visited.add(current_id)

            # Find actions that enable this action
            prerequisites = []
            for node_id in self._kg._nodes.keys():
                edges = self._kg.get_edges_from(node_id)
                for edge in edges:
                    if edge.target == current_id and edge.relation.upper() == "ENABLES":
                        prerequisites.append(node_id)

            # Recursively trace prerequisites
            for prereq_id in prerequisites:
                trace(prereq_id)

            # Add current action to plan
            node = self._kg.get_node(current_id)
            if node:
                plan.append(
                    {
                        "id": current_id,
                        "name": node.properties.get("name", current_id),
                        "type": node.type,
                        "action_type": node.properties.get("action_type", node.type),
                        "target": node.properties.get("target", ""),
                    }
                )

        trace(action_id)
        return plan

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
