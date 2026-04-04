"""YAML-based benchmark loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from ..types import BenchmarkCategory, GenerationParams
from .protocol import TestCase


class YAMLBenchmark:
    """Benchmark loaded from a YAML cases file."""

    def __init__(self, category: BenchmarkCategory, cases_path: Path) -> None:
        self._category = category
        self._cases_path = cases_path

    @property
    def name(self) -> str:
        return self._category.value

    @property
    def category(self) -> BenchmarkCategory:
        return self._category

    def load_cases(self) -> list[TestCase]:
        """Load and parse all test cases from the YAML file."""
        raw = _load_yaml(self._cases_path)
        if not isinstance(raw, list):
            raise ValueError(f"Expected list of cases in {self._cases_path}, got {type(raw)}")
        return [_parse_case(entry, self._category) for entry in raw]


def discover_benchmarks(benchmarks_dir: Path) -> dict[str, YAMLBenchmark]:
    """
    Discover benchmark directories by matching BenchmarkCategory values.

    Each category directory must contain a cases.yaml file.
    """
    found: dict[str, YAMLBenchmark] = {}
    category_names = {c.value for c in BenchmarkCategory}

    if not benchmarks_dir.is_dir():
        return found

    for entry in sorted(benchmarks_dir.iterdir()):
        if not entry.is_dir() or entry.name not in category_names:
            continue
        cases_file = entry / "cases.yaml"
        if not cases_file.exists():
            continue
        category = BenchmarkCategory(entry.name)
        found[entry.name] = YAMLBenchmark(category, cases_file)

    return found


# ---------------------------------------------------------------------------
# Internal parsing
# ---------------------------------------------------------------------------


def _load_yaml(path: Path) -> Any:
    """Load a YAML file."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _parse_case(raw: dict[str, Any], category: BenchmarkCategory) -> TestCase:
    """Parse a raw YAML dict into a TestCase."""
    case_id = raw["id"]
    scorer = raw.get("scorer")
    if not scorer:
        raise ValueError(f"Case '{case_id}' in {category.value} is missing required 'scorer'")
    params = _parse_params(raw.get("params")) if "params" in raw else None

    return TestCase(
        id=case_id,
        category=category,
        description=raw.get("description", ""),
        messages=raw["messages"],
        expected=raw.get("expected", {}),
        scorer=scorer,
        tools=raw.get("tools"),
        params=params,
        metadata=raw.get("metadata", {}),
        steps=raw.get("steps"),
        max_turns=raw.get("max_turns", 1),
    )


def _parse_params(raw: dict[str, Any] | None) -> GenerationParams | None:
    """Parse generation params from YAML."""
    if not raw:
        return None
    return GenerationParams(
        max_tokens=raw.get("max_tokens", 1024),
        temperature=raw.get("temperature", 0.0),
        top_p=raw.get("top_p", 1.0),
        seed=raw.get("seed", 42),
        stop=raw.get("stop"),
    )
