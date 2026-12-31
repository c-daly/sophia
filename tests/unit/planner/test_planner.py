"""Tests for the Planner module."""

import pytest
from sophia.knowledge_graph import Edge, KnowledgeGraph, Node
from sophia.planner import Planner


pytestmark = pytest.mark.unit


def test_planner_creation() -> None:
    """Test creating a planner instance."""
    planner = Planner()
    assert planner is not None
    assert not planner.has_goals()


def test_planner_add_goal() -> None:
    """Test adding goals to the planner."""
    planner = Planner()

    goal1 = {"name": "goal1", "description": "Test goal"}
    planner.add_goal(goal1)

    assert planner.has_goals()
    goals = planner.get_goals()
    assert len(goals) == 1
    assert goals[0] == goal1


def test_planner_get_goals() -> None:
    """Test getting goals from the planner."""
    planner = Planner()

    goal1 = {"name": "goal1"}
    goal2 = {"name": "goal2"}

    planner.add_goal(goal1)
    planner.add_goal(goal2)

    goals = planner.get_goals()
    assert len(goals) == 2
    assert goals[0] == goal1
    assert goals[1] == goal2

    # Ensure it's a copy
    goals.append({"name": "goal3"})
    assert len(planner.get_goals()) == 2


def test_planner_clear_goals() -> None:
    """Test clearing goals from the planner."""
    planner = Planner()

    planner.add_goal({"name": "goal1"})
    planner.add_goal({"name": "goal2"})
    assert planner.has_goals()

    planner.clear_goals()
    assert not planner.has_goals()
    assert len(planner.get_goals()) == 0


def test_planner_has_goals() -> None:
    """Test checking if planner has goals."""
    planner = Planner()

    assert not planner.has_goals()

    planner.add_goal({"name": "goal1"})
    assert planner.has_goals()

    planner.clear_goals()
    assert not planner.has_goals()


@pytest.mark.parametrize(
    "actions, enables, achieves, expected",
    [
        (["a", "b"], [("a", "b"), ("b", "a")], ["a"], []),
        (["a"], [("a", "a")], ["a"], []),
        (["a"], [], [], []),
        (
            ["start", "left", "right", "finish"],
            [
                ("right", "finish"),
                ("left", "finish"),
                ("start", "right"),
                ("start", "left"),
            ],
            ["finish"],
            ["start", "left", "right", "finish"],
        ),
        (
            ["partial", "bad", "setup", "good"],
            [("partial", "bad"), ("bad", "bad"), ("setup", "good")],
            ["bad", "good"],
            ["setup", "good"],
        ),
        (["first", "second"], [], ["second", "first"], ["first"]),
    ],
    ids=["cycle", "self-cycle", "unreachable", "diamond", "fallback", "first-valid"],
)
def test_plan_orders_only_satisfiable_prerequisites(
    actions: list[str],
    enables: list[tuple[str, str]],
    achieves: list[str],
    expected: list[str],
) -> None:
    graph = KnowledgeGraph()
    for action in actions:
        graph.add_node(Node(uuid=action, name=action, type="action"))
    graph.add_node(Node(uuid="goal", name="goal", type="state"))
    for source, target in enables:
        graph.add_edge(Edge(source=source, target=target, relation="ENABLES"))
    for source in achieves:
        graph.add_edge(
            Edge(
                source=source,
                target="goal",
                relation="ACHIEVES",
                properties={"state": "goal"},
            )
        )

    planner = Planner(graph)
    for _ in range(2):
        steps = planner.plan({"target_state": "goal"})
        ids = [step["id"] for step in steps]
        assert ids == expected
        for source, target in enables:
            if target in ids:
                assert ids.index(source) < ids.index(target)
