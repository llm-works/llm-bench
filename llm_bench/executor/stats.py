"""Latency statistics computation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LatencyStats:
    """Percentile statistics for latency measurements."""

    min_ms: float
    max_ms: float
    mean_ms: float
    median_ms: float
    p50_ms: float
    p90_ms: float
    p95_ms: float
    p99_ms: float
    std_ms: float
    count: int

    def to_dict(self) -> dict[str, float | int]:
        """Convert to JSON-serializable dict with rounded values."""
        return {
            "min_ms": round(self.min_ms, 2),
            "max_ms": round(self.max_ms, 2),
            "mean_ms": round(self.mean_ms, 2),
            "median_ms": round(self.median_ms, 2),
            "p50_ms": round(self.p50_ms, 2),
            "p90_ms": round(self.p90_ms, 2),
            "p95_ms": round(self.p95_ms, 2),
            "p99_ms": round(self.p99_ms, 2),
            "std_ms": round(self.std_ms, 2),
            "count": self.count,
        }


def compute_latency_stats(latencies: list[float]) -> LatencyStats | None:
    """
    Compute percentile statistics from latency samples.

    Returns None if fewer than 2 samples.
    """
    if len(latencies) < 2:
        return None

    arr = np.array(latencies, dtype=np.float64)

    return LatencyStats(
        min_ms=float(np.min(arr)),
        max_ms=float(np.max(arr)),
        mean_ms=float(np.mean(arr)),
        median_ms=float(np.median(arr)),
        p50_ms=float(np.percentile(arr, 50)),
        p90_ms=float(np.percentile(arr, 90)),
        p95_ms=float(np.percentile(arr, 95)),
        p99_ms=float(np.percentile(arr, 99)),
        std_ms=float(np.std(arr)),
        count=len(arr),
    )
