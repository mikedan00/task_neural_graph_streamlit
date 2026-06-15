from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class TaskNode:
    """Atomic unit of agent work."""

    node_id: str
    task_type: str
    description: str
    keywords: list[str]
    embedding_hint: str
    success_count: int = 0
    fail_count: int = 0
    avg_duration_ms: float = 0.0
    activation_count: int = 0
    last_activated: float = 0.0
    created_at: float = field(default_factory=time.time)

    @property
    def success_rate(self) -> float:
        total = self.success_count + self.fail_count
        return self.success_count / total if total else 0.0

    @property
    def reliability_score(self) -> float:
        # Frequency bonus prevents a repeatedly successful node from being treated the same as a one-off node.
        freq_bonus = math.log1p(self.activation_count) * 0.05
        return min(1.0, self.success_rate + freq_bonus)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "TaskNode":
        return cls(**data)


@dataclass
class TaskLink:
    """Directed transition between two TaskNode objects. Acts as a synapse."""

    link_id: str
    source_id: str
    target_id: str
    weight: float = 0.5
    traverse_count: int = 0
    success_traverse: int = 0
    fail_traverse: int = 0
    context_tags: list[str] = field(default_factory=list)
    avg_transition_ms: float = 0.0
    created_at: float = field(default_factory=time.time)
    last_traversed: float = 0.0

    @property
    def success_rate(self) -> float:
        total = self.success_traverse + self.fail_traverse
        return self.success_traverse / total if total else 0.0

    def reinforce(self, success: bool, lr: float = 0.15) -> None:
        """Hebbian-style update. Success increases weight; failure attenuates it."""
        self.traverse_count += 1
        self.last_traversed = time.time()
        if success:
            self.success_traverse += 1
            self.weight = min(1.0, self.weight + lr * (1.0 - self.weight))
        else:
            self.fail_traverse += 1
            self.weight = max(0.01, self.weight - (lr * self.weight * 0.5))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "TaskLink":
        return cls(**data)


@dataclass
class ExecutionTrace:
    """Original execution evidence used to update the graph."""

    trace_id: str
    agent_name: str
    agent_version: str
    goal: str
    task_sequence: list[str]
    link_sequence: list[str]
    success: bool
    total_duration_ms: float
    metadata: dict = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ExecutionTrace":
        return cls(**data)


class TaskNeuralGraph:
    """
    Graph memory for agent execution plans.

    Learning pipeline:
    1. Ingest an agent ExecutionTrace.
    2. Activate all task nodes in the trace.
    3. Reinforce directed links according to success/failure.
    4. Promote repeated successful paths to Fast Path cache.
    """

    LEARNING_RATE = 0.15
    FAST_PATH_THRESHOLD = 3

    def __init__(self, db_path: str | Path = "data/task_graph.json"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.nodes: dict[str, TaskNode] = {}
        self.links: dict[str, TaskLink] = {}
        self.traces: list[ExecutionTrace] = []
        self.fast_paths: dict[str, list[str]] = {}
        self._load()

    @staticmethod
    def _hash_goal(goal: str) -> str:
        return "G_" + hashlib.md5(goal.encode("utf-8")).hexdigest()[:8]

    @staticmethod
    def _make_node_id(task_type: str, description: str) -> str:
        raw = f"{task_type}::{description[:120]}"
        return "N_" + hashlib.md5(raw.encode("utf-8")).hexdigest()[:10]

    @staticmethod
    def _make_link_id(src: str, tgt: str) -> str:
        return f"L_{src}_{tgt}"

    def get_or_create_node(
        self,
        task_type: str,
        description: str,
        keywords: Optional[list[str]] = None,
    ) -> TaskNode:
        node_id = self._make_node_id(task_type, description)
        if node_id not in self.nodes:
            self.nodes[node_id] = TaskNode(
                node_id=node_id,
                task_type=task_type,
                description=description,
                keywords=keywords or [],
                embedding_hint=f"[{task_type}] {description}",
            )
        return self.nodes[node_id]

    def activate_node(self, node_id: str, duration_ms: float, success: bool) -> None:
        node = self.nodes.get(node_id)
        if node is None:
            return
        node.activation_count += 1
        node.last_activated = time.time()
        if success:
            node.success_count += 1
        else:
            node.fail_count += 1
        alpha = 0.2
        node.avg_duration_ms = alpha * duration_ms + (1 - alpha) * node.avg_duration_ms

    def get_or_create_link(
        self,
        src_id: str,
        tgt_id: str,
        context_tags: Optional[list[str]] = None,
    ) -> TaskLink:
        link_id = self._make_link_id(src_id, tgt_id)
        if link_id not in self.links:
            self.links[link_id] = TaskLink(
                link_id=link_id,
                source_id=src_id,
                target_id=tgt_id,
                context_tags=context_tags or [],
            )
        return self.links[link_id]

    def reinforce_link(
        self,
        src_id: str,
        tgt_id: str,
        success: bool,
        transition_ms: float = 0.0,
    ) -> None:
        link = self.get_or_create_link(src_id, tgt_id)
        link.reinforce(success=success, lr=self.LEARNING_RATE)
        if transition_ms > 0:
            alpha = 0.2
            link.avg_transition_ms = alpha * transition_ms + (1 - alpha) * link.avg_transition_ms

    def learn_from_trace(self, trace: ExecutionTrace) -> None:
        self.traces.append(trace)
        node_ids = trace.task_sequence
        if not node_ids:
            self._save()
            return

        per_node_ms = trace.total_duration_ms / len(node_ids)
        for node_id in node_ids:
            self.activate_node(node_id, per_node_ms, trace.success)

        for src, tgt in zip(node_ids, node_ids[1:]):
            self.reinforce_link(src, tgt, success=trace.success, transition_ms=per_node_ms)

        self._check_fast_path(trace)
        self._save()

    def _check_fast_path(self, trace: ExecutionTrace) -> None:
        if not trace.success:
            return
        goal_hash = self._hash_goal(trace.goal)
        success_traces = [t for t in self.traces if t.goal == trace.goal and t.success]
        if len(success_traces) >= self.FAST_PATH_THRESHOLD:
            best = min(success_traces, key=lambda t: t.total_duration_ms)
            self.fast_paths[goal_hash] = best.task_sequence

    def get_fast_path(self, goal: str) -> Optional[list[TaskNode]]:
        node_ids = self.fast_paths.get(self._hash_goal(goal))
        if not node_ids:
            return None
        return [self.nodes[nid] for nid in node_ids if nid in self.nodes]

    def find_similar_goal(self, goal: str, top_k: int = 3) -> list[dict]:
        goal_words = set(goal.lower().split())
        if not goal_words:
            return []
        results: list[dict] = []
        for trace in self.traces:
            if not trace.success:
                continue
            trace_words = set(trace.goal.lower().split())
            overlap = len(goal_words & trace_words)
            if overlap:
                score = overlap / max(len(goal_words | trace_words), 1)
                results.append({"trace": trace, "score": score})
        results.sort(key=lambda item: item["score"], reverse=True)
        return results[:top_k]

    def plan_from_experience(self, goal: str) -> dict:
        fast_path = self.get_fast_path(goal)
        if fast_path:
            return {
                "type": "fast_path",
                "confidence": 0.95,
                "nodes": [
                    {
                        "id": n.node_id,
                        "type": n.task_type,
                        "desc": n.description,
                        "reliability": round(n.reliability_score, 3),
                    }
                    for n in fast_path
                ],
                "estimated_ms": round(sum(n.avg_duration_ms for n in fast_path), 1),
                "message": f"경험 기반 Fast Path ({len(fast_path)} steps)",
            }

        similar = self.find_similar_goal(goal, top_k=3)
        if similar:
            trace = similar[0]["trace"]
            nodes = [self.nodes[nid] for nid in trace.task_sequence if nid in self.nodes]
            return {
                "type": "similar_experience",
                "confidence": round(similar[0]["score"], 2),
                "reference_goal": trace.goal,
                "nodes": [
                    {
                        "id": n.node_id,
                        "type": n.task_type,
                        "desc": n.description,
                        "reliability": round(n.reliability_score, 3),
                    }
                    for n in nodes
                ],
                "estimated_ms": round(trace.total_duration_ms, 1),
                "message": f"유사 경험 기반 플랜 (유사도 {similar[0]['score']:.0%})",
            }

        return {
            "type": "no_experience",
            "confidence": 0.0,
            "nodes": [],
            "message": "해당 목표에 대한 경험이 없습니다. 실행 로그를 학습시키면 다음부터 재사용할 수 있습니다.",
        }

    def get_next_best_node(self, current_node_id: str) -> Optional[TaskNode]:
        candidates = [link for link in self.links.values() if link.source_id == current_node_id]
        if not candidates:
            return None
        best_link = max(candidates, key=lambda link: link.weight * link.success_rate)
        return self.nodes.get(best_link.target_id)

    def get_stats(self) -> dict:
        nodes = list(self.nodes.values())
        links = list(self.links.values())
        return {
            "total_nodes": len(nodes),
            "total_links": len(links),
            "total_traces": len(self.traces),
            "fast_paths": len(self.fast_paths),
            "avg_node_reliability": round(sum(n.reliability_score for n in nodes) / max(len(nodes), 1), 3),
            "avg_link_weight": round(sum(l.weight for l in links) / max(len(links), 1), 3),
            "top_nodes": sorted(
                [
                    {
                        "id": n.node_id,
                        "type": n.task_type,
                        "desc": n.description[:80],
                        "activations": n.activation_count,
                        "reliability": round(n.reliability_score, 3),
                    }
                    for n in nodes
                ],
                key=lambda row: row["activations"],
                reverse=True,
            )[:10],
        }

    def export_for_llm_training(self) -> list[dict]:
        samples: list[dict] = []
        for trace in self.traces:
            if not trace.success:
                continue
            nodes = [self.nodes.get(nid) for nid in trace.task_sequence if nid in self.nodes]
            node_descs = [f"[{n.task_type}] {n.description}" for n in nodes if n]
            if not node_descs:
                continue
            samples.append(
                {
                    "instruction": "다음 목표를 달성하기 위한 최적의 업무 수행 단계를 나열하시오.",
                    "input": trace.goal,
                    "output": "\n".join(f"{i + 1}. {desc}" for i, desc in enumerate(node_descs)),
                    "metadata": {
                        "agent": trace.agent_name,
                        "duration_ms": trace.total_duration_ms,
                        "step_count": len(node_descs),
                    },
                }
            )
        return samples

    def reset(self) -> None:
        self.nodes.clear()
        self.links.clear()
        self.traces.clear()
        self.fast_paths.clear()
        self._save()

    def _save(self) -> None:
        data = {
            "nodes": {key: node.to_dict() for key, node in self.nodes.items()},
            "links": {key: link.to_dict() for key, link in self.links.items()},
            "traces": [trace.to_dict() for trace in self.traces],
            "fast_paths": self.fast_paths,
        }
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def _load(self) -> None:
        if not self.db_path.exists():
            return
        try:
            data = json.loads(self.db_path.read_text(encoding="utf-8"))
            self.nodes = {key: TaskNode.from_dict(value) for key, value in data.get("nodes", {}).items()}
            self.links = {key: TaskLink.from_dict(value) for key, value in data.get("links", {}).items()}
            self.traces = [ExecutionTrace.from_dict(value) for value in data.get("traces", [])]
            self.fast_paths = data.get("fast_paths", {})
        except Exception as exc:
            raise RuntimeError(f"Task graph load failed: {self.db_path} / {exc}") from exc
