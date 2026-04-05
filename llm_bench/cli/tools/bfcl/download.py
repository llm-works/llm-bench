"""BFCL download subcommand."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from appinfra.app.tools import Tool, ToolConfig

from ....benchmarks.bfcl.download import download_bfcl_data


class BfclDownloadTool(Tool):
    """Download BFCL benchmark data."""

    def __init__(self, parent: Any = None) -> None:
        super().__init__(
            parent,
            ToolConfig(
                name="download",
                aliases=["dl"],
                help_text="Download BFCL data",
                description="Download BFCL benchmark datasets from GitHub",
            ),
        )

    def add_args(self, parser: Any) -> None:
        """Add download-specific arguments."""
        parser.add_argument("--target-dir", default=None, help="Override download directory")

    def run(self, **kwargs: Any) -> int:
        """Download BFCL benchmark data."""
        config = self.app.config
        default_path = config.get("bfcl", {}).get("data_path", "~/ops/models/benchmarks/bfcl/")
        target = Path(self.args.target_dir or self.args.bfcl_dir or default_path).expanduser()

        self.lg.info(f"downloading BFCL data to {target}")
        try:
            downloaded = download_bfcl_data(target)
            if downloaded:
                self.lg.info(f"downloaded {len(downloaded)} files")
            else:
                self.lg.info("all files already present")
            return 0
        except Exception as e:
            self.lg.error("download failed", extra={"exception": e})
            return 1
