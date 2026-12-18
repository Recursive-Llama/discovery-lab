"""Run records: one JSONL file per run, every event stamped with run id, case, seed, view, round, budget left."""
from __future__ import annotations

import json
from pathlib import Path


class Recorder:
    """Collects events in memory; `write` dumps deterministic JSONL (sorted keys, no timestamps)."""

    def __init__(self, run_id: str, case_id: str, seed: int, view: str, budget: int):
        self.stamp = {"run_id": run_id, "case_id": case_id, "seed": seed, "view": view}
        self.budget = budget
        self.events: list[dict] = []

    def emit(self, type: str, round: int, **fields) -> dict:
        ev = {**self.stamp, "type": type, "round": round, "budget_left": self.budget - fields.pop("used"), **fields}
        self.events.append(ev)
        return ev

    def write(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for ev in self.events:
                f.write(json.dumps(ev, sort_keys=True, ensure_ascii=False) + "\n")


def read_events(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
