from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import dataclass

TASK_TYPE_PATTERNS: dict[str, list[str]] = {
    "search": ["search", "find", "lookup", "query", "retrieve", "fetch", "get", "검색", "조회", "찾기"],
    "analyze": ["analyze", "evaluate", "assess", "compare", "measure", "inspect", "분석", "평가", "검토"],
    "write": ["write", "create", "generate", "compose", "draft", "produce", "작성", "생성", "보고서"],
    "execute": ["execute", "run", "call", "invoke", "perform", "trigger", "실행", "호출"],
    "plan": ["plan", "schedule", "organize", "design", "structure", "계획", "설계", "구성"],
    "classify": ["classify", "categorize", "label", "tag", "sort", "분류", "태깅"],
    "summarize": ["summarize", "condense", "extract", "distill", "요약", "추출"],
    "validate": ["validate", "verify", "check", "test", "assert", "검증", "확인", "테스트"],
    "transform": ["transform", "convert", "translate", "format", "parse", "변환", "변경", "파싱", "번역"],
    "decide": ["decide", "choose", "select", "determine", "resolve", "결정", "선택"],
}


def infer_task_type(text: str) -> str:
    text_lower = text.lower()
    for task_type, keywords in TASK_TYPE_PATTERNS.items():
        if any(keyword in text_lower for keyword in keywords):
            return task_type
    return "general"


def extract_keywords(text: str, max_kw: int = 5) -> list[str]:
    stop_words = {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "to",
        "of", "and", "or", "in", "on", "at", "for", "with", "this", "that", "it", "its",
    }
    words = re.findall(r"\b[a-zA-Z가-힣]{2,}\b", text)
    keywords = [word.lower() for word in words if word.lower() not in stop_words]
    return [word for word, _ in Counter(keywords).most_common(max_kw)]


@dataclass
class RawStep:
    step_index: int
    raw_text: str
    tool_name: str = ""
    tool_input: str = ""
    tool_output: str = ""
    duration_ms: float = 0.0
    success: bool = True
    timestamp: float = 0.0


class TaskDecomposer:
    """Converts OpenClaw/Hermes/generic logs into atomic task-node specs."""

    def decompose_openclaw(self, agent_log: dict) -> list[RawStep]:
        steps: list[RawStep] = []
        raw_steps = agent_log.get("steps", agent_log.get("tool_calls", []))
        for index, step in enumerate(raw_steps):
            ts = step.get("timestamp", time.time())
            duration = step.get("duration_ms", step.get("elapsed", 0))
            function = step.get("function") if isinstance(step.get("function"), dict) else {}
            tool = step.get("tool", function.get("name", ""))
            tool_input = step.get("tool_input", step.get("input", ""))
            tool_output = step.get("tool_output", step.get("output", ""))
            success = step.get("success", step.get("status", "ok") == "ok")
            steps.append(
                RawStep(
                    step_index=index,
                    raw_text=f"{tool}: {tool_input}" if tool else str(tool_input),
                    tool_name=str(tool),
                    tool_input=str(tool_input),
                    tool_output=str(tool_output)[:300],
                    duration_ms=float(duration or 0),
                    success=bool(success),
                    timestamp=float(ts),
                )
            )
        return steps

    def decompose_hermes(self, agent_log: dict) -> list[RawStep]:
        steps: list[RawStep] = []
        raw_actions = agent_log.get("actions", agent_log.get("steps", []))
        for index, action in enumerate(raw_actions):
            action_name = action.get("action", action.get("type", action.get("tool", "")))
            observation = action.get("observation", action.get("result", action.get("tool_output", "")))
            params = action.get("params", action.get("input", action.get("tool_input", "")))
            status = action.get("status", "success")
            steps.append(
                RawStep(
                    step_index=index,
                    raw_text=f"{action_name}: {params} -> {observation}",
                    tool_name=str(action_name),
                    tool_input=str(params),
                    tool_output=str(observation)[:300],
                    duration_ms=float(action.get("duration_ms", 0) or 0),
                    success=status in ("success", "completed", "ok", True),
                    timestamp=float(action.get("timestamp", time.time())),
                )
            )
        return steps

    def decompose_generic(self, agent_log: dict) -> list[RawStep]:
        if "steps" in agent_log:
            return self.decompose_openclaw(agent_log)
        if "actions" in agent_log:
            return self.decompose_hermes(agent_log)
        text_candidates = [
            agent_log.get("task"),
            agent_log.get("goal"),
            agent_log.get("initial_query"),
            agent_log.get("description"),
            agent_log.get("summary"),
        ]
        text = next((str(item) for item in text_candidates if item), "generic task")
        return [RawStep(step_index=0, raw_text=text, tool_name=infer_task_type(text), tool_input=text)]

    def steps_to_node_specs(self, steps: list[RawStep]) -> list[dict]:
        specs: list[dict] = []
        for step in steps:
            base_text = " ".join(part for part in [step.tool_name, step.tool_input, step.raw_text] if part)
            task_type = infer_task_type(base_text)
            description = step.raw_text.strip() or f"{step.tool_name} task"
            specs.append(
                {
                    "task_type": task_type,
                    "description": description[:240],
                    "keywords": extract_keywords(base_text),
                    "duration_ms": step.duration_ms,
                    "success": step.success,
                    "raw": step,
                }
            )
        return specs

    def decompose(self, agent_log: dict, agent_name: str = "unknown") -> list[dict]:
        agent_key = (agent_name or "").lower()
        if agent_key == "openclaw":
            steps = self.decompose_openclaw(agent_log)
        elif agent_key == "hermes":
            steps = self.decompose_hermes(agent_log)
        else:
            steps = self.decompose_generic(agent_log)
        return self.steps_to_node_specs(steps)
