"""Run benchmark command."""

from __future__ import annotations

import asyncio
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from appinfra.app.tools import Tool, ToolConfig
from rich.console import Console
from rich.table import Table

from ...benchmarks.bfcl.loader import BFCL_CATEGORIES, discover_bfcl_benchmarks
from ...benchmarks.loader import discover_benchmarks
from ...benchmarks.protocol import Benchmark
from ...executor.single_turn import SingleTurnExecutor, aggregate_stats
from ...executor.stats import compute_latency_stats
from ...runtime.openai_runtime import OpenAIRuntime
from ...storage.json_storage import JSONStorage
from ...storage.protocol import BenchmarkRun
from ...types import GenerationParams, SampleResult

# BFCL short category names for --category
_BFCL_CATEGORY_NAMES = [name.removeprefix("bfcl_") for name in BFCL_CATEGORIES]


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
        parser.add_argument(
            "benchmark",
            help="Benchmark to run (tool_calling, bfcl, or 'all')",
        )
        parser.add_argument(
            "endpoint",
            help="OpenAI-compatible endpoint URL (e.g., http://localhost:8000/v1)",
        )
        parser.add_argument("--name", default=None, help="Display name for this model")
        parser.add_argument("--samples", "-n", type=int, default=None, help="Samples per category")
        parser.add_argument(
            "--category",
            choices=_BFCL_CATEGORY_NAMES,
            default=None,
            help="BFCL sub-category (only with 'run bfcl')",
        )
        parser.add_argument("--concurrency", "-c", type=int, default=1)
        parser.add_argument("--warmup", "-w", type=int, default=0)
        parser.add_argument("--save", action="store_true", help="Save results to JSON")
        parser.add_argument("--benchmarks-dir", default=None)
        parser.add_argument("--bfcl-dir", default=None, help="BFCL data directory")
        parser.add_argument("--output", "-o", default=None)

    def run(self, **kwargs: Any) -> int:
        """Execute the benchmark run."""
        config = self.app.config
        benchmarks = self._resolve_benchmarks(config)
        if not benchmarks:
            return 1

        runtime = self._connect_runtime()
        if not runtime:
            return 1

        params = _params_from_config(config)
        storage = self._make_storage(config)
        executor = SingleTurnExecutor(
            lg=self.lg,
            concurrency=self.args.concurrency,
            warmup=self.args.warmup,
        )

        all_stats: list[tuple[str, dict[str, Any]]] = []
        for benchmark in benchmarks:
            stats = self._run_single(benchmark, runtime, executor, params, storage)
            all_stats.append((benchmark.name, stats))

        if len(all_stats) > 1:
            self._print_summary(runtime.name, all_stats)
        return 0

    def _connect_runtime(self) -> OpenAIRuntime | None:
        """Create runtime and detect model. Returns None on failure."""
        runtime = OpenAIRuntime(base_url=self.args.endpoint, name=self.args.name)
        try:
            model_id = runtime.detect_model()
            self.lg.info(f"detected model: {model_id}", extra={"endpoint": self.args.endpoint})
            return runtime
        except Exception as e:
            self.lg.error(f"cannot reach endpoint: {e}")
            return None

    def _make_storage(self, config: dict[str, Any]) -> JSONStorage | None:
        """Create storage if --save is set."""
        if not self.args.save:
            return None
        output_dir = self.args.output or config.get("storage", {}).get("path", ".data/runs")
        return JSONStorage(Path(output_dir))

    def _run_single(
        self,
        benchmark: Benchmark,
        runtime: OpenAIRuntime,
        executor: SingleTurnExecutor,
        params: GenerationParams,
        storage: JSONStorage | None,
    ) -> dict[str, Any]:
        """Run a single benchmark category. Returns stats dict."""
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
            storage.save_run(run)
            self.lg.info(f"saved run {run.id}")

        return stats

    # -------------------------------------------------------------------
    # Benchmark resolution
    # -------------------------------------------------------------------

    def _resolve_benchmarks(self, config: dict[str, Any]) -> list[Benchmark]:
        """Resolve which benchmarks to run."""
        name = self.args.benchmark

        if name == "bfcl":
            return self._resolve_bfcl(config)

        # YAML benchmarks
        bench_dir_str = self.args.benchmarks_dir or config.get("benchmarks_path", "benchmarks")
        available: dict[str, Benchmark] = dict(discover_benchmarks(Path(bench_dir_str)))

        if name == "all":
            bfcl = self._resolve_bfcl(config)
            return list(available.values()) + bfcl

        if name not in available:
            names = ", ".join(sorted(list(available.keys()) + ["bfcl"]))
            self.lg.error(f"benchmark '{name}' not found. Available: {names}")
            return []

        return [available[name]]

    def _resolve_bfcl(self, config: dict[str, Any]) -> list[Benchmark]:
        """Resolve BFCL benchmarks, optionally filtered by --category."""
        bfcl_default = config.get("bfcl", {}).get("data_path", "~/ops/models/benchmarks/bfcl/")
        bfcl_dir = Path(self.args.bfcl_dir or bfcl_default).expanduser()
        available = discover_bfcl_benchmarks(bfcl_dir)

        if not available:
            self.lg.error(f"no BFCL data in {bfcl_dir}. Run: llm-bench download bfcl")
            return []

        if self.args.category:
            key = f"bfcl_{self.args.category}"
            if key not in available:
                self.lg.error(f"BFCL category '{self.args.category}' not found")
                return []
            return [available[key]]

        return list(available.values())

    # -------------------------------------------------------------------
    # Output
    # -------------------------------------------------------------------

    def _print_results(self, name: str, stats: dict[str, Any]) -> None:
        """Print per-benchmark results table."""
        table = Table(title=f"Results: {name}")
        table.add_column("Metric", style="bold")
        table.add_column("Value", justify="right")

        table.add_row("Samples", f"{stats['passed_samples']}/{stats['total_samples']}")
        table.add_row("Accuracy", f"{stats['accuracy']:.1%}")
        table.add_row("Tokens/sec", f"{stats['tokens_per_sec']:.1f}")

        ls = stats.get("latency_stats")
        if ls:
            table.add_row("Latency p50", f"{ls['median_ms']:.0f}ms")
            table.add_row("Latency p95", f"{ls['p95_ms']:.0f}ms")

        self.console.print(table)

    def _print_summary(
        self,
        model_name: str,
        results: list[tuple[str, dict[str, Any]]],
    ) -> None:
        """Print summary table across multiple benchmarks."""
        table = Table(title=f"Summary: {model_name}")
        table.add_column("Category", style="bold")
        table.add_column("Accuracy", justify="right")
        table.add_column("Passed", justify="right")
        table.add_column("Total", justify="right")
        table.add_column("Tok/s", justify="right")
        table.add_column("p50", justify="right")

        total_passed, total_samples = _add_summary_rows(table, results)

        overall = total_passed / total_samples if total_samples > 0 else 0.0
        table.add_section()
        table.add_row(
            "overall",
            f"{overall:.1%}",
            str(total_passed),
            str(total_samples),
            "",
            "",
            style="bold",
        )
        self.console.print(table)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _add_summary_rows(
    table: Table,
    results: list[tuple[str, dict[str, Any]]],
) -> tuple[int, int]:
    """Add per-category rows to the summary table. Returns (total_passed, total_samples)."""
    total_passed = 0
    total_samples = 0
    for name, stats in results:
        passed = stats["passed_samples"]
        total = stats["total_samples"]
        total_passed += passed
        total_samples += total
        ls = stats.get("latency_stats")
        p50 = f"{ls['median_ms']:.0f}ms" if ls else "-"
        table.add_row(
            name.removeprefix("bfcl_"),
            f"{stats['accuracy']:.1%}",
            str(passed),
            str(total),
            f"{stats['tokens_per_sec']:.0f}",
            p50,
        )
    return total_passed, total_samples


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
    benchmark: Benchmark,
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
