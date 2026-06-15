import tempfile
from pathlib import Path

from src.adapters import MultiAgentCoordinator
from src.decomposer import TaskDecomposer
from src.sample_logs import HERMES_MARKET, OPENCLAW_KOSPI_OK
from src.task_graph import ExecutionTrace, TaskNeuralGraph


def test_node_idempotent():
    with tempfile.TemporaryDirectory() as tmp:
        graph = TaskNeuralGraph(Path(tmp) / "graph.json")
        n1 = graph.get_or_create_node("search", "동일")
        n2 = graph.get_or_create_node("search", "동일")
        assert n1.node_id == n2.node_id
        assert len(graph.nodes) == 1


def test_link_reinforcement_success_and_failure():
    with tempfile.TemporaryDirectory() as tmp:
        graph = TaskNeuralGraph(Path(tmp) / "graph.json")
        n1 = graph.get_or_create_node("search", "A")
        n2 = graph.get_or_create_node("analyze", "B")
        link = graph.get_or_create_link(n1.node_id, n2.node_id)
        before = link.weight
        link.reinforce(True, lr=0.15)
        assert link.weight > before
        raised = link.weight
        link.reinforce(False, lr=0.15)
        assert link.weight < raised


def test_fast_path_after_three_successes():
    with tempfile.TemporaryDirectory() as tmp:
        graph = TaskNeuralGraph(Path(tmp) / "graph.json")
        n1 = graph.get_or_create_node("search", "S")
        n2 = graph.get_or_create_node("write", "W")
        for index in range(3):
            graph.learn_from_trace(ExecutionTrace(str(index), "agent", "1.0", "목표 XYZ", [n1.node_id, n2.node_id], [], True, 1000.0))
        assert len(graph.fast_paths) == 1
        assert graph.plan_from_experience("목표 XYZ")["type"] == "fast_path"


def test_decomposers():
    dec = TaskDecomposer()
    assert len(dec.decompose(OPENCLAW_KOSPI_OK, "openclaw")) == 7
    assert len(dec.decompose(HERMES_MARKET, "hermes")) == 5


def test_coordinator_learning():
    with tempfile.TemporaryDirectory() as tmp:
        coord = MultiAgentCoordinator(db_path=str(Path(tmp) / "graph.json"))
        for _ in range(3):
            coord.register_completion("openclaw", OPENCLAW_KOSPI_OK, OPENCLAW_KOSPI_OK["task"])
        plan = coord.get_plan(OPENCLAW_KOSPI_OK["task"], "openclaw")
        assert plan["use_plan"] is True
        assert plan["plan_type"] == "fast_path"
