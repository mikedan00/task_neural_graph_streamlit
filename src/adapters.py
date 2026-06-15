from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

from .decomposer import TaskDecomposer
from .task_graph import ExecutionTrace, TaskNeuralGraph


class AgentAdapter:
    def __init__(self, graph: TaskNeuralGraph, agent_name: str):
        self.graph = graph
        self.agent_name = agent_name
        self.decomposer = TaskDecomposer()

    def ingest_execution(self, agent_log: dict, goal: str, agent_version: str = "unknown") -> str:
        node_specs = self.decomposer.decompose(agent_log, self.agent_name)
        if not node_specs:
            return ""

        node_ids: list[str] = []
        for spec in node_specs:
            node = self.graph.get_or_create_node(
                task_type=spec["task_type"],
                description=spec["description"],
                keywords=spec.get("keywords") or [],
            )
            node_ids.append(node.node_id)

        link_ids = [f"L_{src}_{tgt}" for src, tgt in zip(node_ids, node_ids[1:])]
        overall_success = agent_log.get("success", True)
        if isinstance(overall_success, str):
            overall_success = overall_success.lower() in {"true", "ok", "success", "completed", "done"}

        total_ms = agent_log.get("total_duration_ms", agent_log.get("duration_ms"))
        if total_ms is None:
            raw_steps = agent_log.get("steps", agent_log.get("actions", []))
            total_ms = sum(float(step.get("duration_ms", 0) or 0) for step in raw_steps)

        trace = ExecutionTrace(
            trace_id=str(uuid.uuid4())[:8],
            agent_name=self.agent_name,
            agent_version=agent_version,
            goal=goal,
            task_sequence=node_ids,
            link_sequence=link_ids,
            success=bool(overall_success),
            total_duration_ms=float(total_ms or 0),
            metadata={"raw_steps": len(node_specs)},
        )
        self.graph.learn_from_trace(trace)
        return trace.trace_id

    def query_plan(self, goal: str) -> dict:
        return self.graph.plan_from_experience(goal)


class OpenClawAdapter(AgentAdapter):
    def __init__(self, graph: TaskNeuralGraph):
        super().__init__(graph, "openclaw")

    def on_openclaw_complete(self, run_result: dict) -> str:
        goal = run_result.get("task") or run_result.get("goal") or run_result.get("instruction") or "unknown goal"
        version = run_result.get("agent_version", "openclaw-latest")
        return self.ingest_execution(run_result, goal, version)

    def watch_log_dir(self, log_dir: str, poll_interval: float = 5.0) -> None:
        log_path = Path(log_dir)
        processed: set[str] = set()
        while True:
            for file_path in log_path.glob("*.json"):
                if file_path.name in processed:
                    continue
                try:
                    self.on_openclaw_complete(json.loads(file_path.read_text(encoding="utf-8")))
                    processed.add(file_path.name)
                except Exception as exc:
                    print(f"[OpenClaw] log processing failed: {file_path.name}: {exc}")
            time.sleep(poll_interval)

    @staticmethod
    def inject_plan_to_openclaw(goal: str, plan: dict) -> dict:
        if plan["type"] == "no_experience":
            return {"task": goal, "use_plan": False, "message": plan.get("message", "")}
        return {
            "task": goal,
            "plan": [
                {
                    "step": i + 1,
                    "tool": node.get("type", "general"),
                    "description": node.get("desc", ""),
                    "expected_reliability": node.get("reliability", 0.5),
                }
                for i, node in enumerate(plan["nodes"])
            ],
            "use_plan": True,
            "plan_type": plan["type"],
            "plan_confidence": plan["confidence"],
            "estimated_ms": plan.get("estimated_ms", 0),
        }


class HermesAdapter(AgentAdapter):
    def __init__(self, graph: TaskNeuralGraph):
        super().__init__(graph, "hermes")

    def on_hermes_session_end(self, session: dict) -> str:
        goal = session.get("initial_query") or session.get("task") or session.get("goal") or "unknown goal"
        version = session.get("model_version", "hermes-latest")
        session["success"] = session.get("status", "completed") in {"completed", "success", "done"}
        return self.ingest_execution(session, goal, version)

    def as_middleware(self):
        adapter = self

        async def middleware(session_context, call_next):
            start = time.time()
            result = await call_next(session_context)
            session_context["total_duration_ms"] = (time.time() - start) * 1000
            adapter.on_hermes_session_end(session_context)
            return result

        return middleware

    @staticmethod
    def inject_plan_to_hermes(goal: str, plan: dict) -> dict:
        if plan["type"] == "no_experience":
            return {"initial_query": goal, "skip_planning": False, "message": plan.get("message", "")}
        return {
            "initial_query": goal,
            "guided_steps": [
                {
                    "index": i,
                    "action_type": node.get("type", "general"),
                    "description": node.get("desc", ""),
                    "confidence": node.get("reliability", 0.5),
                }
                for i, node in enumerate(plan["nodes"])
            ],
            "skip_planning": plan["confidence"] > 0.8,
            "plan_source": "task_neural_graph",
            "plan_confidence": plan["confidence"],
        }


class MultiAgentCoordinator:
    def __init__(self, db_path: str = "data/task_graph.json"):
        self.graph = TaskNeuralGraph(db_path=db_path)
        self.adapters: dict[str, AgentAdapter] = {
            "openclaw": OpenClawAdapter(self.graph),
            "hermes": HermesAdapter(self.graph),
        }

    def register_completion(self, agent_name: str, agent_log: dict, goal: str) -> str:
        agent_key = (agent_name or "").lower()
        adapter = self.adapters.get(agent_key) or AgentAdapter(self.graph, agent_name or "generic")
        version = agent_log.get("agent_version") or agent_log.get("model_version") or "unknown"
        return adapter.ingest_execution(agent_log, goal, version)

    def get_plan(self, goal: str, target_agent: str = "openclaw") -> dict:
        raw_plan = self.graph.plan_from_experience(goal)
        adapter = self.adapters.get((target_agent or "").lower())
        if isinstance(adapter, OpenClawAdapter):
            return adapter.inject_plan_to_openclaw(goal, raw_plan)
        if isinstance(adapter, HermesAdapter):
            return adapter.inject_plan_to_hermes(goal, raw_plan)
        return raw_plan

    def get_stats(self) -> dict:
        return self.graph.get_stats()
