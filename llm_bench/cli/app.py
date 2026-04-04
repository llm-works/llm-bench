"""CLI application entry point using appinfra framework."""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "llm_bench.cli"

from typing import Any

from appinfra.app.builder import AppBuilder

from .tools.run import RunTool


def create_app() -> Any:
    """Create the llm-bench CLI application."""
    return (
        AppBuilder("llm-bench")
        .with_description("Agent-focused LLM benchmarking suite")
        .with_version("0.1.0")
        .logging.with_level("info")
        .with_location(1)
        .done()
        .tools.with_tool(RunTool())
        .done()
        .build()
    )


def main() -> int:
    """Main CLI entry point."""
    app = create_app()
    return app.main()  # type: ignore[no-any-return]


if __name__ == "__main__":
    raise SystemExit(main())
