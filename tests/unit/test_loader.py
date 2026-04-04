"""Tests for YAML benchmark loader."""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_bench.benchmarks.loader import YAMLBenchmark, discover_benchmarks
from llm_bench.types import BenchmarkCategory

# Path to the actual benchmarks directory in the project
BENCHMARKS_DIR = Path(__file__).parents[2] / "benchmarks"


@pytest.mark.unit
class TestYAMLBenchmark:
    def test_load_tool_calling_cases(self) -> None:
        cases_path = BENCHMARKS_DIR / "tool_calling" / "cases.yaml"
        if not cases_path.exists():
            pytest.skip("tool_calling cases.yaml not found")

        benchmark = YAMLBenchmark(BenchmarkCategory.TOOL_CALLING, cases_path)
        cases = benchmark.load_cases()

        assert len(cases) >= 5
        assert benchmark.name == "tool_calling"
        assert benchmark.category == BenchmarkCategory.TOOL_CALLING

    def test_case_structure(self) -> None:
        cases_path = BENCHMARKS_DIR / "tool_calling" / "cases.yaml"
        if not cases_path.exists():
            pytest.skip("tool_calling cases.yaml not found")

        benchmark = YAMLBenchmark(BenchmarkCategory.TOOL_CALLING, cases_path)
        cases = benchmark.load_cases()
        first = cases[0]

        assert first.id == "tc_001"
        assert first.category == BenchmarkCategory.TOOL_CALLING
        assert first.scorer == "tool_call"
        assert len(first.messages) >= 2
        assert first.tools is not None
        assert "tool_calls" in first.expected

    def test_case_with_metadata(self) -> None:
        cases_path = BENCHMARKS_DIR / "tool_calling" / "cases.yaml"
        if not cases_path.exists():
            pytest.skip("tool_calling cases.yaml not found")

        benchmark = YAMLBenchmark(BenchmarkCategory.TOOL_CALLING, cases_path)
        cases = benchmark.load_cases()

        # tc_005 has metadata
        tc_005 = next((c for c in cases if c.id == "tc_005"), None)
        assert tc_005 is not None
        assert "note" in tc_005.metadata


@pytest.mark.unit
class TestDiscoverBenchmarks:
    def test_discovers_tool_calling(self) -> None:
        if not BENCHMARKS_DIR.exists():
            pytest.skip("benchmarks directory not found")

        found = discover_benchmarks(BENCHMARKS_DIR)
        assert "tool_calling" in found
        assert found["tool_calling"].category == BenchmarkCategory.TOOL_CALLING

    def test_empty_dir(self, tmp_path: Path) -> None:
        found = discover_benchmarks(tmp_path)
        assert found == {}

    def test_missing_dir(self, tmp_path: Path) -> None:
        found = discover_benchmarks(tmp_path / "nonexistent")
        assert found == {}

    def test_ignores_non_category_dirs(self, tmp_path: Path) -> None:
        (tmp_path / "not_a_category").mkdir()
        (tmp_path / "not_a_category" / "cases.yaml").write_text("[]")
        found = discover_benchmarks(tmp_path)
        assert found == {}
