"""JSON file storage backend."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from ..executor.stats import LatencyStats
from .protocol import BenchmarkRun


class JSONStorage:
    """Persist benchmark runs as JSON files."""

    def __init__(self, base_dir: Path) -> None:
        self._base_dir = base_dir
        self._base_dir.mkdir(parents=True, exist_ok=True)

    def save_run(self, run: BenchmarkRun) -> str:
        """Save run to a JSON file. Returns run ID."""
        path = self._base_dir / f"{_safe_filename(run.id)}.json"
        data = _serialize_run(run)
        path.write_text(json.dumps(data, indent=2, default=str))
        return run.id

    def load_run(self, run_id: str) -> BenchmarkRun:
        """Load a run by ID."""
        path = self._base_dir / f"{_safe_filename(run_id)}.json"
        if not path.exists():
            raise FileNotFoundError(f"Run not found: {run_id}")
        data = json.loads(path.read_text())
        return _deserialize_run(data)

    def list_runs(
        self,
        model_name: str | None = None,
        benchmark_name: str | None = None,
        limit: int | None = None,
    ) -> list[BenchmarkRun]:
        """List runs with optional filters, newest first."""
        runs = []
        for path in sorted(self._base_dir.glob("*.json"), reverse=True):
            try:
                data = json.loads(path.read_text())
                run = _deserialize_run(data)
            except Exception:
                continue

            if model_name and run.model_name != model_name:
                continue
            if benchmark_name and run.benchmark_name != benchmark_name:
                continue

            runs.append(run)
            if limit and len(runs) >= limit:
                break

        return runs


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def _safe_filename(name: str) -> str:
    """Sanitize a string for use as a filename (no path traversal)."""
    return name.replace("/", "_").replace("\\", "_").replace("..", "_")


def _serialize_run(run: BenchmarkRun) -> dict[str, Any]:
    """Convert a BenchmarkRun to a JSON-serializable dict."""
    data = asdict(run)
    data["timestamp"] = run.timestamp.isoformat()
    if run.latency_stats:
        data["latency_stats"] = run.latency_stats.to_dict()
    return data


def _deserialize_run(data: dict[str, Any]) -> BenchmarkRun:
    """Reconstruct a BenchmarkRun from a JSON dict."""
    data["timestamp"] = datetime.fromisoformat(data["timestamp"])

    stats_data = data.get("latency_stats")
    if stats_data and isinstance(stats_data, dict):
        data["latency_stats"] = LatencyStats(**stats_data)
    else:
        data["latency_stats"] = None

    return BenchmarkRun(**data)
