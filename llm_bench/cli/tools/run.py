"""Run benchmark command."""

from __future__ import annotations

import asyncio
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import yaml
from appinfra.app.tools import Tool, ToolConfig
from rich.console import Console
from rich.table import Table

from ...benchmarks.loader import YAMLBenchmark, discover_benchmarks
from ...executor.single_turn import SingleTurnExecutor, aggregate_stats
from ...executor.stats import compute_latency_stats
from ...runtime.openai_runtime import OpenAIRuntime
from ...storage.json_storage import JSONStorage
from ...storage.protocol import BenchmarkRun
from ...types import GenerationParams, SampleResult


class RunTool(Tool):
    """Run benchmarks against a model."""

    def __init__(self, parent: Any = None) -> None:
        super().__init__(
            parent,
            ToolConfig(
                name="run",
                aliases=["r"],
                help_text="Run a benchmark",
                description="Execute a benchmark suite against a model",
            ),
        )
        self.console = Console()

    def add_args(self, parser: Any) -> None:
        """Add command-line arguments."""
        parser.add_argument("benchmark", help="Benchmark category (e.g., tool_calling) or 'all'")
        parser.add_argument(
            "endpoint",
            help="OpenAI-compatible endpoint URL (e.g., http://localhost:18000/v1)",
        )
        parser.add_argument("--name", default=None, help="Optional display name for this model")
        parser.add_argument("--samples", "-n", type=int, default=None, help="Limit samples")
        parser.add_argument("--concurrency", "-c", type=int, default=1)
        parser.add_argument("--warmup", "-w", type=int, default=0)
        parser.add_argument("--save", action="store_true", help="Save results to JSON")
        parser.add_argument("--benchmarks-dir", default=None)
        parser.add_argument("--output", "-o", default=None)

    def run(self, **kwargs: Any) -> int:
        """Execute the benchmark run."""
        config = self._load_config()
        benchmarks = self._resolve_benchmarks(config)
        if not benchmarks:
            return 1

        runtime = OpenAIRuntime(base_url=self.args.endpoint, name=self.args.name)

        try:
            model_id = runtime.detect_model()
            self.lg.info(f"detected model: {model_id}", extra={"endpoint": self.args.endpoint})
        except Exception as e:
            self.lg.error(f"cannot reach endpoint: {e}")
            return 1

        params = _params_from_config(config)
        output_dir = self.args.output or config.get("storage", {}).get("path", ".data/runs")
        storage = JSONStorage(Path(output_dir)) if self.args.save else None

        executor = SingleTurnExecutor(
            lg=self.lg,
            concurrency=self.args.concurrency,
            warmup=self.args.warmup,
        )

        for benchmark in benchmarks:
            self._run_single(benchmark, runtime, executor, params, storage)

        return 0

    def _run_single(
        self,
        benchmark: YAMLBenchmark,
        runtime: OpenAIRuntime,
        executor: SingleTurnExecutor,
        params: GenerationParams,
        storage: JSONStorage | None,
    ) -> None:
        """Run a single benchmark category."""
        cases = benchmark.load_cases()
        if self.args.samples:
            cases = cases[: self.args.samples]

        self.lg.info(f"running {benchmark.name}", extra={"cases": len(cases)})

        t0 = time.perf_counter()
        results = asyncio.run(executor.run_benchmark(cases, runtime, params))
        wall_time_ms = (time.perf_counter() - t0) * 1000
        stats = aggregate_stats(results, wall_time_ms=wall_time_ms)

        self._print_results(benchmark.name, stats)

        if storage:
            run = _build_run(
                benchmark,
                runtime,
                stats,
                results,
                concurrency=self.args.concurrency,
                warmup=self.args.warmup,
            )
            run_id = storage.save_run(run)
            self.lg.info(f"saved run {run_id}")

    def _resolve_benchmarks(self, config: dict[str, Any]) -> list[YAMLBenchmark]:
        """Resolve which benchmarks to run."""
        bench_dir_str = self.args.benchmarks_dir or config.get("benchmarks_path", "benchmarks")
        bench_dir = Path(bench_dir_str)
        available = discover_benchmarks(bench_dir)

        if self.args.benchmark == "all":
            return list(available.values())

        if self.args.benchmark not in available:
            names = ", ".join(sorted(available.keys()))
            self.lg.error(f"benchmark '{self.args.benchmark}' not found. Available: {names}")
            return []

        return [available[self.args.benchmark]]

    def _load_config(self) -> dict[str, Any]:
        """Load bench.yaml configuration."""
        bench_path = Path("etc/bench.yaml")
        if not bench_path.exists():
            return {}
        with open(bench_path) as f:
            return yaml.safe_load(f) or {}

    def _print_results(self, name: str, stats: dict[str, Any]) -> None:
        """Print results as a rich table."""
        table = Table(title=f"Results: {name}")
        table.add_column("Metric", style="bold")
        table.add_column("Value", justify="right")

        total = stats["total_samples"]
        passed = stats["passed_samples"]
        accuracy = stats["accuracy"]

        table.add_row("Samples", f"{passed}/{total}")
        table.add_row("Accuracy", f"{accuracy:.1%}")
        table.add_row("Tokens/sec", f"{stats['tokens_per_sec']:.1f}")
        table.add_row("Prompt tokens", str(stats["total_prompt_tokens"]))
        table.add_row("Completion tokens", str(stats["total_completion_tokens"]))

        ls = stats.get("latency_stats")
        if ls:
            table.add_row("Latency p50", f"{ls['median_ms']:.0f}ms")
            table.add_row("Latency p95", f"{ls['p95_ms']:.0f}ms")
            table.add_row("Latency p99", f"{ls['p99_ms']:.0f}ms")

        self.console.print(table)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _params_from_config(config: dict[str, Any]) -> GenerationParams:
    """Extract generation params from config dict."""
    gen = config.get("defaults", {}).get("generation", {})
    return GenerationParams(
        max_tokens=gen.get("max_tokens", 1024),
        temperature=gen.get("temperature", 0.0),
        top_p=gen.get("top_p", 1.0),
        seed=gen.get("seed", 42),
    )


def _build_run(
    benchmark: YAMLBenchmark,
    runtime: OpenAIRuntime,
    stats: dict[str, Any],
    results: list[SampleResult],
    concurrency: int = 1,
    warmup: int = 0,
) -> BenchmarkRun:
    """Build a BenchmarkRun from executor results."""
    now = datetime.now()
    short_uuid = uuid4().hex[:8]
    run_id = f"{now.strftime('%Y%m%d_%H%M%S')}_{runtime.name}_{benchmark.name}_{short_uuid}"

    latencies = [r.total_latency_ms for r in results if r.total_latency_ms > 0]

    return BenchmarkRun(
        id=run_id,
        timestamp=now,
        model_name=runtime.name,
        model_id=runtime.model_id,
        benchmark_name=benchmark.name,
        category=benchmark.category.value,
        total_samples=stats["total_samples"],
        passed_samples=stats["passed_samples"],
        accuracy=stats["accuracy"],
        total_prompt_tokens=stats["total_prompt_tokens"],
        total_completion_tokens=stats["total_completion_tokens"],
        tokens_per_sec=stats["tokens_per_sec"],
        total_latency_ms=sum(latencies),
        latency_stats=compute_latency_stats(latencies),
        sample_results=[_sample_to_dict(r) for r in results],
        git_commit=_get_git_commit(),
        concurrency=concurrency,
        warmup_samples=warmup,
    )


def _sample_to_dict(result: SampleResult) -> dict[str, Any]:
    """Convert SampleResult to a serializable dict."""
    return {
        "case_id": result.case_id,
        "passed": result.passed,
        "error": result.error,
        "latency_ms": result.total_latency_ms,
        "prompt_tokens": result.total_prompt_tokens,
        "completion_tokens": result.total_completion_tokens,
        "scores": [
            {"score": s.score, "passed": s.passed, "details": s.details} for s in result.scores
        ],
    }


def _get_git_commit() -> str | None:
    """Get current git commit hash."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return result.stdout.strip() if result.returncode == 0 else None
    except Exception:
        return None
