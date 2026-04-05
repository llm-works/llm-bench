"""BFCL (Berkeley Function Calling Leaderboard) dataset.

Reads BFCL v4 JSONL test and answer files, producing TestCase objects
compatible with the existing benchmark pipeline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from appinfra.log import Logger

from ...types import BenchmarkCategory
from ..protocol import TestCase

# ---------------------------------------------------------------------------
# BFCL category → file mapping
# ---------------------------------------------------------------------------

BFCL_CATEGORIES: dict[str, tuple[str, str | None]] = {
    "bfcl_simple": (
        "BFCL_v4_simple_python.json",
        "possible_answer/BFCL_v4_simple_python.json",
    ),
    "bfcl_multiple": (
        "BFCL_v4_multiple.json",
        "possible_answer/BFCL_v4_multiple.json",
    ),
    "bfcl_parallel": (
        "BFCL_v4_parallel.json",
        "possible_answer/BFCL_v4_parallel.json",
    ),
    "bfcl_parallel_multiple": (
        "BFCL_v4_parallel_multiple.json",
        "possible_answer/BFCL_v4_parallel_multiple.json",
    ),
    "bfcl_irrelevance": (
        "BFCL_v4_irrelevance.json",
        None,
    ),
}


# ---------------------------------------------------------------------------
# BFCLBenchmark
# ---------------------------------------------------------------------------


class BFCLBenchmark:
    """Benchmark loaded from BFCL JSONL files."""

    def __init__(
        self,
        bench_name: str,
        data_dir: Path,
        question_file: str,
        answer_file: str | None,
    ) -> None:
        self._name = bench_name
        self._data_dir = data_dir
        self._question_file = question_file
        self._answer_file = answer_file

    @property
    def name(self) -> str:
        return self._name

    @property
    def category(self) -> BenchmarkCategory:
        return BenchmarkCategory.TOOL_CALLING

    def load_cases(self) -> list[TestCase]:
        """Load and join question + answer JSONL files into TestCase objects."""
        questions = _load_jsonl(self._data_dir / self._question_file)
        answers = _load_answers(self._data_dir / self._answer_file) if self._answer_file else {}
        return _build_cases(questions, answers, self._name)


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


def discover_bfcl_benchmarks(lg: Logger, data_dir: Path) -> dict[str, BFCLBenchmark]:
    """Scan data_dir for available BFCL categories. Returns name → BFCLBenchmark."""
    if not data_dir.is_dir():
        return {}

    found: dict[str, BFCLBenchmark] = {}
    for name, (q_file, a_file) in BFCL_CATEGORIES.items():
        if (data_dir / q_file).exists():
            if a_file and not (data_dir / a_file).exists():
                lg.warning(f"BFCL {name}: answer file missing at {data_dir / a_file}")
            found[name] = BFCLBenchmark(name, data_dir, q_file, a_file)
    return found


# ---------------------------------------------------------------------------
# JSONL loading
# ---------------------------------------------------------------------------


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file (one JSON object per line)."""
    entries = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def _load_answers(path: Path) -> dict[str, list[dict[str, Any]]]:
    """Load answer JSONL into a dict keyed by id."""
    if not path.exists():
        return {}
    answers: dict[str, list[dict[str, Any]]] = {}
    for entry in _load_jsonl(path):
        answers[entry["id"]] = entry.get("ground_truth", [])
    return answers


# ---------------------------------------------------------------------------
# TestCase construction
# ---------------------------------------------------------------------------


def _build_cases(
    questions: list[dict[str, Any]],
    answers: dict[str, list[dict[str, Any]]],
    bench_name: str,
) -> list[TestCase]:
    """Join questions and answers by id into TestCase objects."""
    cases = []
    for q in questions:
        case_id = q["id"]
        gt = answers.get(case_id, [])
        cases.append(
            TestCase(
                id=case_id,
                category=BenchmarkCategory.TOOL_CALLING,
                description=bench_name,
                messages=_convert_question(q["question"]),
                expected={"bfcl_ground_truth": gt},
                scorer="bfcl",
                tools=_convert_functions(q.get("function", [])),
                metadata={"source": "bfcl", "benchmark": bench_name},
            )
        )
    return cases


def _convert_question(raw: list[Any]) -> list[dict[str, Any]]:
    """Unwrap BFCL's nested question format: [[{role, content}]] → [{role, content}]."""
    if raw and isinstance(raw[0], list):
        return raw[0]
    return raw


def _convert_functions(raw_funcs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert BFCL function definitions to OpenAI-compatible tool format."""
    return [
        {
            "name": f["name"],
            "description": f.get("description", ""),
            "parameters": _fix_schema_types(f.get("parameters", {})),
        }
        for f in raw_funcs
    ]


def _fix_schema_types(schema: dict[str, Any]) -> dict[str, Any]:
    """Recursively replace 'type': 'dict' with 'type': 'object' in JSON schemas."""
    result: dict[str, Any] = {}
    for key, value in schema.items():
        if key == "type" and value == "dict":
            result[key] = "object"
        elif isinstance(value, dict):
            result[key] = _fix_schema_types(value)
        elif isinstance(value, list):
            result[key] = [_fix_schema_types(v) if isinstance(v, dict) else v for v in value]
        else:
            result[key] = value
    return result
