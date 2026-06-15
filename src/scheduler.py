from __future__ import annotations

import json
import threading
import time
from datetime import datetime
from pathlib import Path

from .task_graph import TaskNeuralGraph
from .training_pipeline import LLMTrainingPipeline


class ContinualLearningScheduler:
    def __init__(
        self,
        graph_path: str = "data/task_graph.json",
        output_dir: str = "data/llm_training",
        retrain_threshold: int = 10,
        nightly_hour: int = 3,
    ):
        self.graph_path = graph_path
        self.output_dir = Path(output_dir)
        self.retrain_threshold = retrain_threshold
        self.nightly_hour = nightly_hour
        self._last_trace_count = 0
        self._lock = threading.Lock()
        self._running = False
        self._log: list[dict] = []

    def check_and_update(self, force: bool = False) -> dict | None:
        with self._lock:
            graph = TaskNeuralGraph(self.graph_path)
            current_count = len(graph.traces)
            delta = current_count - self._last_trace_count
            if not force and delta < self.retrain_threshold:
                return None
            self._last_trace_count = current_count
            return self._run_update(graph)

    def _run_update(self, graph: TaskNeuralGraph) -> dict:
        start = time.time()
        counts = LLMTrainingPipeline(graph).export_all(str(self.output_dir))
        stats = graph.get_stats()
        record = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "elapsed_sec": round(time.time() - start, 2),
            "traces": stats["total_traces"],
            "nodes": stats["total_nodes"],
            "links": stats["total_links"],
            "fast_paths": stats["fast_paths"],
            "exported": counts,
        }
        self._log.append(record)
        self._save_log(record)
        return record

    def run_nightly(self, blocking: bool = True):
        if not blocking:
            thread = threading.Thread(target=self.run_nightly, kwargs={"blocking": True}, daemon=True)
            thread.start()
            return thread
        self._running = True
        while self._running:
            now = datetime.now()
            if now.hour == self.nightly_hour and now.minute == 0:
                self.check_and_update(force=True)
                time.sleep(60)
            time.sleep(30)

    def stop(self) -> None:
        self._running = False

    def _save_log(self, record: dict) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with (self.output_dir / "scheduler_log.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
