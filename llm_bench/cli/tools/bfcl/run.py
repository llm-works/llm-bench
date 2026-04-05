"""BFCL run subcommand."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

from appinfra.app.tools import Tool, ToolConfig
from rich.console import Console
from rich.table import Table

from ....benchmarks.bfcl.dataset import (
    BFCL_CATEGORIES,
    discover_bfcl_benchmarks,
)
from ....benchmarks.protocol import Benchmark
from ....executor.single_turn import SingleTurnExecutor, aggregate_stats
from ....runtime.openai_runtime import OpenAIRuntime
from ....storage.json_storage import JSONStorage
from ....types import GenerationParams
from ..run import _build_run, _params_from_config

# Short category names for --category
_CATEGORY_NAMES = [name.removeprefix("bfcl_") for name in BFCL_CATEGORIES]

# Valid scorer choices
_SCORER_CHOICES = ["official", "custom"]

# Maps --scorer value to scorer registry name
_SCORER_MAP = {
    "official": "bfcl_official",
    "custom": "bfcl_custom",
}


class BfclRunTool(Tool):
    """Run BFCL benchmarks against a model."""

    def __init__(self, parent: Any = None) -> None:
        super().__init__(
            parent,
            ToolConfig(
                name="run",
                aliases=["r"],
                help_text="Run BFCL benchmarks",
                description="Execute BFCL benchmark suite against a model",
            ),
        )
        self.console = Console()

    def add_args(self, parser: Any) -> None:
        """Add BFCL run arguments."""
        parser.add_argument(
            "endpoint",
            help="OpenAI-compatible endpoint URL (e.g., http://localhost:8000/v1)",
        )
        parser.add_argument("--name", default=None, help="Display name for this model")
        parser.add_argument(
            "--scorer",
            choices=_SCORER_CHOICES,
            default="official",
            help="Scoring mode: official (binary AST) or custom (partial credit)",
        )
        parser.add_argument(
            "--category",
            choices=_CATEGORY_NAMES,
            default=None,
            help="Run only this BFCL sub-category",
        )
        parser.add_argument("--samples", "-n", type=int, default=None, help="Samples per category")
        parser.add_argument("--concurrency", "-c", type=int, default=1)
        parser.add_argument("--warmup", "-w", type=int, default=0)
        parser.add_argument("--save", action="store_true", help="Save results to JSON")
        parser.add_argument("--output", "-o", default=None)

    def run(self, **kwargs: Any) -> int:
        """Execute the BFCL benchmark run."""
        benchmarks = self._resolve_benchmarks()
        if not benchmarks:
            return 1

        runtime = self._connect_runtime()
        if not runtime:
            return 1

        self._apply_scorer_override(benchmarks)

        config = self.app.config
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

    # -------------------------------------------------------------------
    # Setup
    # -------------------------------------------------------------------

    def _resolve_benchmarks(self) -> list[Benchmark]:
        """Resolve BFCL benchmarks, optionally filtered by --category."""
        config = self.app.config
        bfcl_default = config.get("bfcl", {}).get("data_path", "~/ops/models/benchmarks/bfcl/")
        bfcl_dir = Path(self.args.bfcl_dir or bfcl_default).expanduser()
        available = discover_bfcl_benchmarks(self.lg, bfcl_dir)

        if not available:
            self.lg.error(f"no BFCL data in {bfcl_dir}. Run: llm-bench bfcl download")
            return []

        if self.args.category:
            key = f"bfcl_{self.args.category}"
            if key not in available:
                self.lg.error(f"BFCL category '{self.args.category}' not found")
                return []
            return [available[key]]

        return list(available.values())

    def _apply_scorer_override(self, benchmarks: list[Benchmark]) -> None:
        """Override scorer on all loaded cases based on --scorer flag."""
        scorer_name = _SCORER_MAP[self.args.scorer]
        for benchmark in benchmarks:
            for case in benchmark.load_cases():
                case.scorer = scorer_name

    def _connect_runtime(self) -> OpenAIRuntime | None:
        """Create runtime and detect model."""
        runtime = OpenAIRuntime(base_url=self.args.endpoint, name=self.args.name)
        try:
            model_id = runtime.detect_model()
            self.lg.info(f"detected model: {model_id}", extra={"endpoint": self.args.endpoint})
            return runtime
        except Exception as e:
            self.lg.error("cannot reach endpoint", extra={"exception": e})
            return None

    def _make_storage(self, config: dict[str, Any]) -> JSONStorage | None:
        """Create storage if --save is set."""
        if not self.args.save:
            return None
        output_dir = self.args.output or config.get("storage", {}).get("path", ".data/runs")
        return JSONStorage(Path(output_dir))

    # -------------------------------------------------------------------
    # Execution
    # -------------------------------------------------------------------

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
        """Print summary table across BFCL categories."""
        table = Table(title=f"BFCL Summary: {model_name} ({self.args.scorer})")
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


def _add_summary_rows(
    table: Table,
    results: list[tuple[str, dict[str, Any]]],
) -> tuple[int, int]:
    """Add per-category rows to summary table. Returns (total_passed, total_samples)."""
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
