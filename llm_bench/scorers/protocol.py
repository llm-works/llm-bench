"""Scorer protocol definition."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from ..benchmarks.protocol import TestCase
    from ..types import SampleResult, ScoreResult


@runtime_checkable
class Scorer(Protocol):
    """Protocol for scoring model outputs against expected results."""

    @property
    def name(self) -> str:
        """Scorer identifier (e.g., 'tool_call', 'json_schema')."""
        ...

    def score(self, case: TestCase, result: SampleResult) -> ScoreResult:
        """
        Score a test case result.

        Args:
            case: The test case definition (contains expected output).
            result: The model's actual output (contains turns with messages/tool_calls).

        Returns:
            ScoreResult with score (0-1), passed flag, and details.
        """
        ...
