"""Tests for BFCL benchmark dataset."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from llm_bench.benchmarks.bfcl.dataset import (
    BFCLBenchmark,
    _convert_functions,
    _convert_question,
    _fix_schema_types,
    _load_jsonl,
    discover_bfcl_benchmarks,
)
from llm_bench.types import BenchmarkCategory


def _write_jsonl(path: Path, entries: list[dict]) -> None:
    """Write entries as JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for entry in entries:
            f.write(json.dumps(entry) + "\n")


@pytest.mark.unit
class TestLoadJsonl:
    def test_reads_jsonl(self, tmp_path: Path) -> None:
        path = tmp_path / "test.json"
        _write_jsonl(path, [{"id": "a"}, {"id": "b"}])

        result = _load_jsonl(path)
        assert len(result) == 2
        assert result[0]["id"] == "a"

    def test_skips_blank_lines(self, tmp_path: Path) -> None:
        path = tmp_path / "test.json"
        path.write_text('{"id": "a"}\n\n{"id": "b"}\n')

        result = _load_jsonl(path)
        assert len(result) == 2


@pytest.mark.unit
class TestConvertQuestion:
    def test_unwraps_nested_list(self) -> None:
        raw = [[{"role": "user", "content": "hello"}]]
        result = _convert_question(raw)
        assert result == [{"role": "user", "content": "hello"}]

    def test_already_flat(self) -> None:
        raw = [{"role": "user", "content": "hello"}]
        result = _convert_question(raw)
        assert result == [{"role": "user", "content": "hello"}]


@pytest.mark.unit
class TestFixSchemaTypes:
    def test_replaces_dict_with_object(self) -> None:
        schema = {"type": "dict", "properties": {"a": {"type": "string"}}}
        result = _fix_schema_types(schema)
        assert result["type"] == "object"
        assert result["properties"]["a"]["type"] == "string"

    def test_nested_dict_replacement(self) -> None:
        schema = {
            "type": "dict",
            "properties": {"nested": {"type": "dict", "properties": {"x": {"type": "integer"}}}},
        }
        result = _fix_schema_types(schema)
        assert result["type"] == "object"
        assert result["properties"]["nested"]["type"] == "object"

    def test_leaves_other_types(self) -> None:
        schema = {"type": "string"}
        assert _fix_schema_types(schema)["type"] == "string"


@pytest.mark.unit
class TestConvertFunctions:
    def test_converts_to_tool_format(self) -> None:
        raw = [
            {
                "name": "calc",
                "description": "Calculate",
                "parameters": {"type": "dict", "properties": {"x": {"type": "integer"}}},
            }
        ]
        result = _convert_functions(raw)
        assert len(result) == 1
        assert result[0]["name"] == "calc"
        assert result[0]["parameters"]["type"] == "object"


@pytest.mark.unit
class TestBFCLBenchmark:
    def test_load_cases_joins_by_id(self, tmp_path: Path) -> None:
        _write_jsonl(
            tmp_path / "questions.json",
            [
                {
                    "id": "q1",
                    "question": [[{"role": "user", "content": "test"}]],
                    "function": [{"name": "fn", "parameters": {"type": "dict"}}],
                }
            ],
        )
        _write_jsonl(
            tmp_path / "possible_answer" / "questions.json",
            [{"id": "q1", "ground_truth": [{"fn": {"arg": [42]}}]}],
        )

        bench = BFCLBenchmark("test", tmp_path, "questions.json", "possible_answer/questions.json")
        cases = bench.load_cases()

        assert len(cases) == 1
        assert cases[0].id == "q1"
        assert cases[0].scorer == "bfcl"
        assert cases[0].expected["bfcl_ground_truth"] == [{"fn": {"arg": [42]}}]
        assert cases[0].category == BenchmarkCategory.TOOL_CALLING

    def test_load_cases_irrelevance(self, tmp_path: Path) -> None:
        _write_jsonl(
            tmp_path / "irr.json",
            [
                {
                    "id": "irr1",
                    "question": [[{"role": "user", "content": "calculate area"}]],
                    "function": [{"name": "bmi", "parameters": {"type": "dict"}}],
                }
            ],
        )

        bench = BFCLBenchmark("bfcl_irrelevance", tmp_path, "irr.json", None)
        cases = bench.load_cases()

        assert len(cases) == 1
        assert cases[0].expected["bfcl_ground_truth"] == []

    def test_name_and_category(self, tmp_path: Path) -> None:
        bench = BFCLBenchmark("bfcl_simple", tmp_path, "q.json", "a.json")
        assert bench.name == "bfcl_simple"
        assert bench.category == BenchmarkCategory.TOOL_CALLING


@pytest.mark.unit
class TestDiscoverBfclBenchmarks:
    def test_finds_available_categories(self, tmp_path: Path) -> None:
        _write_jsonl(tmp_path / "BFCL_v4_simple_python.json", [{"id": "q1"}])
        _write_jsonl(tmp_path / "BFCL_v4_multiple.json", [{"id": "q2"}])

        found = discover_bfcl_benchmarks(MagicMock(), tmp_path)
        assert "bfcl_simple" in found
        assert "bfcl_multiple" in found
        assert "bfcl_parallel" not in found

    def test_missing_dir(self, tmp_path: Path) -> None:
        found = discover_bfcl_benchmarks(MagicMock(), tmp_path / "nonexistent")
        assert found == {}

    def test_warns_missing_answer_file(self, tmp_path: Path) -> None:
        _write_jsonl(tmp_path / "BFCL_v4_simple_python.json", [{"id": "q1"}])
        lg = MagicMock()

        discover_bfcl_benchmarks(lg, tmp_path)
        lg.warning.assert_called_once()
