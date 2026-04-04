"""Smoke test: package imports."""

from __future__ import annotations

import pytest


@pytest.mark.unit
def test_import() -> None:
    import llm_bench  # noqa: F811

    assert llm_bench.__doc__ is not None
