"""Single-turn benchmark executor."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from appinfra.log import Logger

from ..benchmarks.protocol import TestCase
from ..runtime.protocol import Runtime
from ..scorers.registry import get_scorer
from ..types import (
    ChatMessage,
    GenerationParams,
    GenerationResult,
    SampleResult,
    ToolDefinition,
)
from .stats import LatencyStats, compute_latency_stats


class SingleTurnExecutor:
    """Execute single-turn benchmarks with concurrency and retry support."""

    def __init__(
        self,
        lg: Logger,
        concurrency: int = 1,
        warmup: int = 0,
        retry_count: int = 3,
        retry_delay: float = 1.0,
    ) -> None:
        self._lg = lg
        self._concurrency = concurrency
        self._warmup = warmup
        self._retry_count = retry_count
        self._retry_delay = retry_delay

    async def run_benchmark(
        self,
        cases: list[TestCase],
        runtime: Runtime,
        params: GenerationParams,
    ) -> list[SampleResult]:
        """Run all cases and return results."""
        if not cases:
            return []

        if self._warmup > 0:
            await self._run_warmup(cases, runtime, params)

        if self._concurrency > 1:
            return await self._run_concurrent(cases, runtime, params)
        return await self._run_sequential(cases, runtime, params)

    async def execute(
        self,
        case: TestCase,
        runtime: Runtime,
        params: GenerationParams,
    ) -> SampleResult:
        """Execute a single test case (total_latency_ms includes retries)."""
        t0 = time.perf_counter()
        try:
            effective_params = case.params or params
            messages = _build_messages(case.messages)
            tools = _build_tools(case.tools) if case.tools else None
            gen_result = await self._generate_with_retry(runtime, messages, effective_params, tools)
            sample = _score_result(case, gen_result)
            sample.total_latency_ms = (time.perf_counter() - t0) * 1000
            return sample
        except Exception as e:
            elapsed = (time.perf_counter() - t0) * 1000
            return SampleResult(
                case_id=case.id, passed=False, error=str(e), total_latency_ms=elapsed
            )

    # -------------------------------------------------------------------
    # Execution strategies
    # -------------------------------------------------------------------

    async def _run_sequential(
        self,
        cases: list[TestCase],
        runtime: Runtime,
        params: GenerationParams,
    ) -> list[SampleResult]:
        """Run cases one at a time."""
        results = []
        total = len(cases)

        for i, case in enumerate(cases):
            result = await self.execute(case, runtime, params)
            results.append(result)
            self._log_progress(i + 1, total, results)

        return results

    async def _run_concurrent(
        self,
        cases: list[TestCase],
        runtime: Runtime,
        params: GenerationParams,
    ) -> list[SampleResult]:
        """Run cases concurrently with semaphore."""
        semaphore = asyncio.Semaphore(self._concurrency)
        results: list[SampleResult | None] = [None] * len(cases)

        async def run_one(idx: int, case: TestCase) -> None:
            async with semaphore:
                results[idx] = await self.execute(case, runtime, params)

        tasks = [run_one(i, c) for i, c in enumerate(cases)]
        await asyncio.gather(*tasks)

        passed = sum(1 for r in results if r and r.passed)
        self._lg.info(
            "benchmark complete",
            extra={"total": len(cases), "passed": passed},
        )
        return [r for r in results if r is not None]

    async def _run_warmup(
        self,
        cases: list[TestCase],
        runtime: Runtime,
        params: GenerationParams,
    ) -> None:
        """Run warmup requests (results discarded)."""
        self._lg.info(f"running {self._warmup} warmup requests")
        for i in range(self._warmup):
            case = cases[i % len(cases)]
            messages = _build_messages(case.messages)
            tools = _build_tools(case.tools) if case.tools else None
            try:
                await runtime.generate(messages, params, tools)
            except Exception:
                self._lg.debug(f"warmup request {i + 1} failed (ignored)")

    # -------------------------------------------------------------------
    # Retry logic
    # -------------------------------------------------------------------

    async def _generate_with_retry(
        self,
        runtime: Runtime,
        messages: list[ChatMessage],
        params: GenerationParams,
        tools: list[ToolDefinition] | None,
    ) -> GenerationResult:
        """Generate with exponential backoff retry."""
        last_error: Exception | None = None
        for attempt in range(self._retry_count):
            try:
                return await runtime.generate(messages, params, tools)
            except Exception as e:
                last_error = e
                if attempt < self._retry_count - 1:
                    delay = self._retry_delay * (2**attempt)
                    self._lg.warning(
                        f"generation failed (attempt {attempt + 1}), retrying in {delay}s",
                        extra={"exception": e},
                    )
                    await asyncio.sleep(delay)
        raise last_error  # type: ignore[misc]

    # -------------------------------------------------------------------
    # Progress logging
    # -------------------------------------------------------------------

    def _log_progress(
        self,
        current: int,
        total: int,
        results: list[SampleResult],
    ) -> None:
        """Log progress at ~10% intervals."""
        step = max(1, total // 10)
        if current % step != 0 and current != total:
            return
        passed = sum(1 for r in results if r.passed)
        pct = (current * 100) // total
        acc = (passed * 100) // current if current > 0 else 0
        self._lg.debug(
            "running samples",
            extra={"progress": f"{pct}%", "completed": current, "total": total, "accuracy": acc},
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_messages(raw: list[dict[str, Any]]) -> list[ChatMessage]:
    """Convert raw YAML message dicts to ChatMessage objects."""
    return [ChatMessage(role=m["role"], content=m.get("content")) for m in raw]


def _build_tools(raw: list[dict[str, Any]]) -> list[ToolDefinition]:
    """Convert raw YAML tool dicts to ToolDefinition objects."""
    return [
        ToolDefinition(
            name=t["name"],
            description=t.get("description", ""),
            parameters=t.get("parameters", {}),
        )
        for t in raw
    ]


def _score_result(case: TestCase, gen_result: GenerationResult) -> SampleResult:
    """Score a generation result against the test case expectations."""
    sample = SampleResult(
        case_id=case.id,
        passed=False,
        turns=[gen_result],
        total_latency_ms=gen_result.latency_ms,
        total_prompt_tokens=gen_result.prompt_tokens,
        total_completion_tokens=gen_result.completion_tokens,
    )

    if not case.scorer:
        sample.passed = True
        return sample

    scorer = get_scorer(case.scorer)
    score_result = scorer.score(case, sample)
    sample.scores = [score_result]
    sample.passed = score_result.passed
    return sample


def aggregate_stats(
    results: list[SampleResult],
    wall_time_ms: float | None = None,
) -> dict[str, Any]:
    """Compute aggregate statistics from sample results."""
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    latencies = [r.total_latency_ms for r in results if r.total_latency_ms > 0]
    prompt_tokens = sum(r.total_prompt_tokens for r in results)
    completion_tokens = sum(r.total_completion_tokens for r in results)

    latency_stats: LatencyStats | None = compute_latency_stats(latencies)
    # Use wall-clock time for throughput when available (correct under concurrency)
    elapsed_s = (wall_time_ms / 1000) if wall_time_ms else (sum(latencies) / 1000)
    tokens_per_sec = completion_tokens / elapsed_s if elapsed_s > 0 else 0.0

    return {
        "total_samples": total,
        "passed_samples": passed,
        "accuracy": passed / total if total > 0 else 0.0,
        "total_prompt_tokens": prompt_tokens,
        "total_completion_tokens": completion_tokens,
        "tokens_per_sec": round(tokens_per_sec, 1),
        "latency_stats": latency_stats.to_dict() if latency_stats else None,
    }
