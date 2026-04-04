"""CLI application entry point using appinfra framework."""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__" and __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "llm_bench.cli"

from importlib.metadata import PackageNotFoundError, version
from typing import Any

from appinfra.app.builder import AppBuilder

from .tools.download import DownloadTool
from .tools.run import RunTool


def create_app() -> Any:
    """Create the llm-bench CLI application."""
    return (
        AppBuilder("llm-bench")
        .with_description("Agent-focused LLM benchmarking suite")
        .with_version(_get_version())
        .with_config_file("llm-bench.yaml")
        .tools.with_tool(RunTool())
        .with_tool(DownloadTool())
        .done()
        .build()
    )


def _get_version() -> str:
    """Read version from package metadata, fallback to dev."""
    try:
        return version("llm-bench")
    except PackageNotFoundError:
        return "0.0.0.dev0"


def main() -> int:
    """Main CLI entry point."""
    app = create_app()
    return app.main()  # type: ignore[no-any-return]


if __name__ == "__main__":
    raise SystemExit(main())
