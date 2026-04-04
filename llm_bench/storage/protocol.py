"""Storage protocol and BenchmarkRun definition."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol, runtime_checkable

from ..executor.stats import LatencyStats


@dataclass
class BenchmarkRun:
    """Complete benchmark run results."""

    id: str
    timestamp: datetime
    model_name: str
    model_id: str
    benchmark_name: str
    category: str

    # Aggregate metrics
    total_samples: int
    passed_samples: int
    accuracy: float

    # Token metrics
    total_prompt_tokens: int
    total_completion_tokens: int
    tokens_per_sec: float

    # Latency
    total_latency_ms: float
    latency_stats: LatencyStats | None = None

    # Per-sample results
    sample_results: list[dict[str, Any]] = field(default_factory=list)

    # Reproducibility
    git_commit: str | None = None

    # Execution parameters
    concurrency: int = 1
    warmup_samples: int = 0

    # Metadata
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Storage(Protocol):
    """Protocol for result storage."""

    def save_run(self, run: BenchmarkRun) -> str:
        """Save a benchmark run, return the run ID."""
        ...

    def load_run(self, run_id: str) -> BenchmarkRun:
        """Load a specific run by ID."""
        ...

    def list_runs(
        self,
        model_name: str | None = None,
        benchmark_name: str | None = None,
        limit: int | None = None,
    ) -> list[BenchmarkRun]:
        """List runs with optional filters."""
        ...
