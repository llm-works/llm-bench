"""Executor protocol definition."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from ..benchmarks.protocol import TestCase
    from ..runtime.protocol import Runtime
    from ..types import GenerationParams, SampleResult


@runtime_checkable
class Executor(Protocol):
    """Protocol for benchmark execution strategies."""

    async def execute(
        self,
        case: TestCase,
        runtime: Runtime,
        params: GenerationParams,
    ) -> SampleResult:
        """
        Execute a single test case against a runtime.

        Args:
            case: Test case to execute.
            runtime: Model runtime.
            params: Default generation parameters.

        Returns:
            SampleResult with turns, scores, and pass/fail.
        """
        ...
