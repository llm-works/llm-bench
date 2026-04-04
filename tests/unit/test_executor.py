"""Tests for single-turn executor with mock runtime."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from llm_bench.benchmarks.protocol import TestCase
from llm_bench.executor.single_turn import SingleTurnExecutor, aggregate_stats
from llm_bench.executor.stats import LatencyStats, compute_latency_stats
from llm_bench.types import (
    BenchmarkCategory,
    ChatMessage,
    GenerationParams,
    GenerationResult,
    SampleResult,
    ToolCall,
)


def _make_mock_runtime(tool_calls: list[ToolCall] | None = None, content: str | None = None):
    """Create a mock runtime that returns the given response."""
    msg = ChatMessage(role="assistant", content=content, tool_calls=tool_calls)
    gen_result = GenerationResult(
        message=msg,
        prompt_tokens=20,
        completion_tokens=10,
        latency_ms=50.0,
        tokens_per_sec=200.0,
    )

    runtime = AsyncMock()
    runtime.name = "test-model"
    runtime.model_id = "test/model-1"
    runtime.generate = AsyncMock(return_value=gen_result)
    runtime.is_available.return_value = True
    return runtime


def _make_case(
    case_id: str = "tc_001",
    expected_calls: list[dict] | None = None,
) -> TestCase:
    """Helper: build a tool_calling TestCase."""
    return TestCase(
        id=case_id,
        category=BenchmarkCategory.TOOL_CALLING,
        description="test",
        messages=[
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "What's the weather?"},
        ],
        tools=[
            {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object", "properties": {"location": {"type": "string"}}},
            }
        ],
        expected={
            "tool_calls": expected_calls
            or [{"function_name": "get_weather", "arguments": {"location": "NYC"}}]
        },
        scorer="tool_call",
    )


def _make_lg():
    """Create a minimal mock logger."""
    lg = AsyncMock()
    lg.info = lambda *a, **kw: None
    lg.warning = lambda *a, **kw: None
    return lg


@pytest.mark.unit
class TestSingleTurnExecutor:
    async def test_execute_single_case_pass(self) -> None:
        runtime = _make_mock_runtime(
            tool_calls=[
                ToolCall(id="1", function_name="get_weather", arguments={"location": "NYC"})
            ]
        )
        case = _make_case()
        executor = SingleTurnExecutor(lg=_make_lg())

        result = await executor.execute(case, runtime, GenerationParams())

        assert result.passed is True
        assert result.case_id == "tc_001"
        assert len(result.turns) == 1
        assert result.total_latency_ms == 50.0

    async def test_execute_single_case_fail(self) -> None:
        runtime = _make_mock_runtime(content="I don't know")
        case = _make_case()
        executor = SingleTurnExecutor(lg=_make_lg())

        result = await executor.execute(case, runtime, GenerationParams())

        assert result.passed is False

    async def test_run_benchmark_multiple_cases(self) -> None:
        runtime = _make_mock_runtime(
            tool_calls=[
                ToolCall(id="1", function_name="get_weather", arguments={"location": "NYC"})
            ]
        )
        cases = [_make_case(f"tc_{i:03d}") for i in range(3)]
        executor = SingleTurnExecutor(lg=_make_lg())

        results = await executor.run_benchmark(cases, runtime, GenerationParams())

        assert len(results) == 3
        assert all(r.passed for r in results)

    async def test_run_benchmark_empty(self) -> None:
        runtime = _make_mock_runtime()
        executor = SingleTurnExecutor(lg=_make_lg())

        results = await executor.run_benchmark([], runtime, GenerationParams())

        assert results == []

    async def test_runtime_error_caught(self) -> None:
        runtime = _make_mock_runtime()
        runtime.generate = AsyncMock(side_effect=TimeoutError("Connection timed out"))
        case = _make_case()
        executor = SingleTurnExecutor(lg=_make_lg(), retry_count=1)

        result = await executor.execute(case, runtime, GenerationParams())

        assert result.passed is False
        assert "timed out" in (result.error or "")


@pytest.mark.unit
class TestLatencyStats:
    def test_compute_stats(self) -> None:
        latencies = [10.0, 20.0, 30.0, 40.0, 50.0]
        stats = compute_latency_stats(latencies)

        assert stats is not None
        assert stats.count == 5
        assert stats.min_ms == 10.0
        assert stats.max_ms == 50.0
        assert stats.mean_ms == 30.0

    def test_too_few_samples(self) -> None:
        assert compute_latency_stats([10.0]) is None
        assert compute_latency_stats([]) is None

    def test_to_dict_rounded(self) -> None:
        stats = LatencyStats(
            min_ms=10.123,
            max_ms=50.789,
            mean_ms=30.456,
            median_ms=30.0,
            p50_ms=30.0,
            p90_ms=46.0,
            p95_ms=48.0,
            p99_ms=49.6,
            std_ms=14.142,
            count=5,
        )
        d = stats.to_dict()
        assert d["min_ms"] == 10.12
        assert d["count"] == 5


@pytest.mark.unit
class TestAggregateStats:
    def test_basic_aggregation(self) -> None:
        results = [
            SampleResult(
                case_id="t1",
                passed=True,
                total_latency_ms=100.0,
                total_prompt_tokens=20,
                total_completion_tokens=10,
            ),
            SampleResult(
                case_id="t2",
                passed=False,
                total_latency_ms=200.0,
                total_prompt_tokens=25,
                total_completion_tokens=15,
            ),
        ]
        stats = aggregate_stats(results)

        assert stats["total_samples"] == 2
        assert stats["passed_samples"] == 1
        assert stats["accuracy"] == 0.5
        assert stats["total_prompt_tokens"] == 45
        assert stats["total_completion_tokens"] == 25

    def test_empty(self) -> None:
        stats = aggregate_stats([])
        assert stats["total_samples"] == 0
        assert stats["accuracy"] == 0.0
