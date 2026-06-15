from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from .task_graph import TaskNeuralGraph


class LLMTrainingPipeline:
    def __init__(self, graph: TaskNeuralGraph):
        self.graph = graph

    def generate_sft_dataset(self, min_reliability: float = 0.6) -> list[dict]:
        samples: list[dict] = []
        for trace in self.graph.traces:
            if not trace.success:
                continue
            nodes = [self.graph.nodes.get(nid) for nid in trace.task_sequence if nid in self.graph.nodes]
            nodes = [node for node in nodes if node and node.reliability_score >= min_reliability]
            if len(nodes) < 2:
                continue
            steps_text = "\n".join(f"Step {i + 1} [{node.task_type}]: {node.description}" for i, node in enumerate(nodes))
            samples.append(
                {
                    "type": "plan_generation",
                    "messages": [
                        {"role": "system", "content": "당신은 AI 에이전트 작업 계획 전문가입니다. 목표를 최소 단위 업무 단계로 분해하세요."},
                        {"role": "user", "content": f"다음 목표를 달성하기 위한 단계별 실행 계획을 작성하세요:\n\n{trace.goal}"},
                        {"role": "assistant", "content": steps_text},
                    ],
                    "metadata": {"agent": trace.agent_name, "step_count": len(nodes), "duration_ms": trace.total_duration_ms},
                }
            )
            for index in range(len(nodes) - 1):
                prev_steps = "\n".join(
                    f"{j + 1}. [{nodes[j].task_type}] {nodes[j].description}" for j in range(index + 1)
                )
                next_node = nodes[index + 1]
                samples.append(
                    {
                        "type": "next_step_prediction",
                        "messages": [
                            {"role": "system", "content": "목표와 완료된 단계를 보고 다음 행동을 예측하세요."},
                            {"role": "user", "content": f"목표: {trace.goal}\n\n완료된 단계:\n{prev_steps}\n\n다음 단계는?"},
                            {"role": "assistant", "content": f"[{next_node.task_type}] {next_node.description}"},
                        ],
                        "metadata": {"step_index": index + 1},
                    }
                )
        return samples

    def generate_reward_dataset(self) -> list[dict]:
        samples: list[dict] = []
        goal_traces: dict[str, list] = {}
        for trace in self.graph.traces:
            goal_traces.setdefault(trace.goal, []).append(trace)
        for goal, traces in goal_traces.items():
            success_traces = [trace for trace in traces if trace.success]
            fail_traces = [trace for trace in traces if not trace.success]
            if not success_traces:
                continue
            best_success = min(success_traces, key=lambda trace: trace.total_duration_ms)
            chosen = self._trace_to_steps(best_success)
            if fail_traces:
                rejected = self._trace_to_steps(fail_traces[0]) or "Step 1: 잘못된 접근으로 중단됨"
                samples.append(
                    {
                        "type": "dpo_preference_pair",
                        "prompt": f"목표를 달성하기 위한 실행 계획:\n{goal}",
                        "chosen": chosen,
                        "rejected": rejected,
                        "metadata": {"goal": goal, "reason": "success_vs_failure"},
                    }
                )
            if len(success_traces) >= 2:
                ordered = sorted(success_traces, key=lambda trace: trace.total_duration_ms)
                if ordered[0].total_duration_ms < ordered[-1].total_duration_ms * 0.7:
                    samples.append(
                        {
                            "type": "efficiency_preference",
                            "prompt": f"목표: {goal}",
                            "chosen": self._trace_to_steps(ordered[0]),
                            "rejected": self._trace_to_steps(ordered[-1]),
                            "metadata": {"reason": "faster_execution"},
                        }
                    )
        return samples

    def generate_rag_knowledge_base(self) -> list[dict]:
        docs: list[dict] = []
        for node in self.graph.nodes.values():
            if node.activation_count < 1:
                continue
            docs.append(
                {
                    "doc_type": "task_node",
                    "doc_id": node.node_id,
                    "content": (
                        f"업무 유형: {node.task_type}\n설명: {node.description}\n키워드: {', '.join(node.keywords)}\n"
                        f"성공률: {node.success_rate:.0%}\n평균 수행 시간: {node.avg_duration_ms:.0f}ms\n활성화 횟수: {node.activation_count}회"
                    ),
                    "embedding_text": node.embedding_hint,
                    "metadata": {"type": node.task_type, "reliability": node.reliability_score},
                }
            )
        for goal_hash, node_ids in self.graph.fast_paths.items():
            nodes = [self.graph.nodes.get(nid) for nid in node_ids if nid in self.graph.nodes]
            goal_text = next(
                (trace.goal for trace in self.graph.traces if self.graph._hash_goal(trace.goal) == goal_hash),
                goal_hash,
            )
            step_text = "\n".join(f"{i + 1}. [{node.task_type}] {node.description}" for i, node in enumerate(nodes) if node)
            docs.append(
                {
                    "doc_type": "fast_path",
                    "doc_id": goal_hash,
                    "content": f"목표: {goal_text}\n검증된 실행 경로 ({len(nodes)} 단계):\n{step_text}",
                    "embedding_text": goal_text,
                    "metadata": {"goal_hash": goal_hash, "step_count": len(nodes), "source": "fast_path"},
                }
            )
        return docs

    def export_all(self, output_dir: str = "data/llm_training") -> dict[str, int]:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        datasets = {
            "sft": ("sft_dataset.jsonl", self.generate_sft_dataset()),
            "dpo": ("dpo_dataset.jsonl", self.generate_reward_dataset()),
            "rag": ("rag_knowledge_base.jsonl", self.generate_rag_knowledge_base()),
        }
        for _, (filename, rows) in datasets.items():
            with (out / filename).open("w", encoding="utf-8") as file:
                for row in rows:
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")
        guide = self._generate_training_guide(*(len(rows) for _, rows in datasets.values()))
        (out / "TRAINING_GUIDE.md").write_text(guide, encoding="utf-8")
        return {key: len(rows) for key, (_, rows) in datasets.items()}

    def _trace_to_steps(self, trace) -> str:
        nodes = [self.graph.nodes.get(nid) for nid in trace.task_sequence if nid in self.graph.nodes]
        return "\n".join(f"{i + 1}. [{node.task_type}] {node.description}" for i, node in enumerate(nodes) if node)

    @staticmethod
    def _generate_training_guide(sft_count: int, dpo_count: int, rag_count: int) -> str:
        return f"""# TaskNeuralGraph LLM 학습 가이드

생성일: {dt.datetime.now().strftime('%Y-%m-%d %H:%M')}

## 데이터 현황
| 유형 | 파일 | 샘플 수 | 용도 |
|---|---:|---:|---|
| SFT | sft_dataset.jsonl | {sft_count} | Instruction-Following |
| DPO | dpo_dataset.jsonl | {dpo_count} | 선호도 정렬 |
| RAG | rag_knowledge_base.jsonl | {rag_count} | 검색 증강 |

## 권장 운용
1. 운영 앱에서는 우선 RAG/프롬프트 주입으로 Fast Path를 활용합니다.
2. SFT 샘플이 충분히 누적되면 LoRA/SFT를 별도 학습 환경에서 수행합니다.
3. 실패 trace는 DPO 선호도 데이터로 축적해 잘못된 경로를 억제합니다.
"""
