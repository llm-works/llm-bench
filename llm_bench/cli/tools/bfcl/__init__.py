"""BFCL benchmark CLI tool group."""

from __future__ import annotations

from typing import Any

from appinfra.app.tools import Tool, ToolConfig

from .download import BfclDownloadTool
from .run import BfclRunTool


class BfclTool(Tool):
    """BFCL benchmark commands."""

    def __init__(self, parent: Any = None) -> None:
        super().__init__(
            parent,
            ToolConfig(
                name="bfcl",
                help_text="BFCL benchmark commands",
                description="Berkeley Function Calling Leaderboard benchmarks",
            ),
        )
        self.add_tool(BfclRunTool(self))
        self.add_tool(BfclDownloadTool(self))

    def add_args(self, parser: Any) -> None:
        """Add shared BFCL arguments available to all subcommands."""
        parser.add_argument("--bfcl-dir", default=None, help="BFCL data directory")

    def run(self, **kwargs: Any) -> int:
        result: int = self.group.run(**kwargs)
        return result
