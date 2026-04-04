"""Benchmark protocol and test case definitions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from ..types import BenchmarkCategory, GenerationParams


@dataclass
class TestCase:
    """A single benchmark test case loaded from YAML."""

    id: str
    category: BenchmarkCategory
    description: str
    messages: list[dict[str, Any]]
    expected: dict[str, Any]
    scorer: str
    tools: list[dict[str, Any]] | None = None
    params: GenerationParams | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    # Multi-step fields (Phase 3)
    steps: list[dict[str, Any]] | None = None
    max_turns: int = 1


@runtime_checkable
class Benchmark(Protocol):
    """Protocol for benchmark suites."""

    @property
    def name(self) -> str:
        """Benchmark name (matches directory name, e.g., 'tool_calling')."""
        ...

    @property
    def category(self) -> BenchmarkCategory:
        """Benchmark category."""
        ...

    def load_cases(self) -> list[TestCase]:
        """Load all test cases for this benchmark."""
        ...
