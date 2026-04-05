"""Scorer registry — maps names to scorer constructors."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .protocol import Scorer

_SCORERS: dict[str, Callable[..., Scorer]] = {}


def register_scorer(name: str, constructor: Callable[..., Scorer]) -> None:
    """Register a scorer constructor by name."""
    if name in _SCORERS:
        raise ValueError(f"Scorer '{name}' is already registered")
    _SCORERS[name] = constructor


def get_scorer(name: str, **kwargs: Any) -> Scorer:
    """Get a scorer instance by name."""
    if name not in _SCORERS:
        available = ", ".join(sorted(_SCORERS))
        raise ValueError(f"Unknown scorer '{name}'. Available: {available}")
    return _SCORERS[name](**kwargs)


def list_scorers() -> list[str]:
    """Return registered scorer names."""
    return sorted(_SCORERS)


def _auto_register() -> None:
    """Register built-in scorers on import."""
    from ..benchmarks.bfcl.scorer_custom import BFCLCustomScorer
    from ..benchmarks.bfcl.scorer_official import BFCLScorer
    from .tool_call import ToolCallScorer

    register_scorer("bfcl", BFCLScorer)
    register_scorer("bfcl_official", BFCLScorer)
    register_scorer("bfcl_custom", BFCLCustomScorer)
    register_scorer("tool_call", ToolCallScorer)


_auto_register()
