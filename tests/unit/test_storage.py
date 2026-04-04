"""Tests for JSON storage backend."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from llm_bench.storage.json_storage import JSONStorage
from llm_bench.storage.protocol import BenchmarkRun


def _make_run(run_id: str = "test_run_001", model_name: str = "test-model") -> BenchmarkRun:
    """Helper: build a minimal BenchmarkRun."""
    return BenchmarkRun(
        id=run_id,
        timestamp=datetime(2026, 4, 4, 12, 0, 0),
        model_name=model_name,
        model_id="test/model-1",
        benchmark_name="tool_calling",
        category="tool_calling",
        total_samples=5,
        passed_samples=4,
        accuracy=0.8,
        total_prompt_tokens=100,
        total_completion_tokens=50,
        tokens_per_sec=200.0,
        total_latency_ms=500.0,
        sample_results=[{"case_id": "tc_001", "passed": True}],
    )


@pytest.mark.unit
class TestJSONStorage:
    def test_save_and_load(self, tmp_path: Path) -> None:
        storage = JSONStorage(tmp_path / "runs")
        run = _make_run()

        saved_id = storage.save_run(run)
        assert saved_id == "test_run_001"

        loaded = storage.load_run("test_run_001")
        assert loaded.id == run.id
        assert loaded.accuracy == 0.8
        assert loaded.model_name == "test-model"

    def test_load_nonexistent(self, tmp_path: Path) -> None:
        storage = JSONStorage(tmp_path / "runs")

        with pytest.raises(FileNotFoundError):
            storage.load_run("nonexistent")

    def test_list_runs(self, tmp_path: Path) -> None:
        storage = JSONStorage(tmp_path / "runs")
        storage.save_run(_make_run("run_001", "model-a"))
        storage.save_run(_make_run("run_002", "model-b"))
        storage.save_run(_make_run("run_003", "model-a"))

        all_runs = storage.list_runs()
        assert len(all_runs) == 3

    def test_list_runs_filter_model(self, tmp_path: Path) -> None:
        storage = JSONStorage(tmp_path / "runs")
        storage.save_run(_make_run("run_001", "model-a"))
        storage.save_run(_make_run("run_002", "model-b"))

        filtered = storage.list_runs(model_name="model-a")
        assert len(filtered) == 1
        assert filtered[0].model_name == "model-a"

    def test_list_runs_limit(self, tmp_path: Path) -> None:
        storage = JSONStorage(tmp_path / "runs")
        for i in range(5):
            storage.save_run(_make_run(f"run_{i:03d}"))

        limited = storage.list_runs(limit=2)
        assert len(limited) == 2
        # Verify newest-first ordering (reverse alphabetical by filename)
        assert limited[0].id == "run_004"
        assert limited[1].id == "run_003"

    def test_creates_directory(self, tmp_path: Path) -> None:
        nested = tmp_path / "a" / "b" / "runs"
        storage = JSONStorage(nested)
        storage.save_run(_make_run())
        assert nested.exists()
