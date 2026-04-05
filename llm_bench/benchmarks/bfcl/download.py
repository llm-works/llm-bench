"""Download BFCL benchmark data from GitHub."""

from __future__ import annotations

import urllib.request
from pathlib import Path

from .dataset import BFCL_CATEGORIES

BFCL_BASE_URL = (
    "https://raw.githubusercontent.com/ShishirPatil/gorilla"
    "/main/berkeley-function-call-leaderboard/bfcl_eval/data"
)


def download_bfcl_data(
    target_dir: Path,
    categories: list[str] | None = None,
) -> list[str]:
    """Download BFCL test and answer files. Returns list of downloaded files."""
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "possible_answer").mkdir(exist_ok=True)

    to_download = categories or list(BFCL_CATEGORIES.keys())
    downloaded: list[str] = []

    for name in to_download:
        if name not in BFCL_CATEGORIES:
            raise ValueError(f"Unknown BFCL category: {name}")

        q_file, a_file = BFCL_CATEGORIES[name]
        downloaded += _download_pair(target_dir, q_file, a_file)

    return downloaded


def _download_pair(target_dir: Path, q_file: str, a_file: str | None) -> list[str]:
    """Download a question file and its optional answer file."""
    downloaded: list[str] = []

    if _download_file(f"{BFCL_BASE_URL}/{q_file}", target_dir / q_file):
        downloaded.append(q_file)

    if a_file and _download_file(f"{BFCL_BASE_URL}/{a_file}", target_dir / a_file):
        downloaded.append(a_file)

    return downloaded


def _download_file(url: str, dest: Path) -> bool:
    """Download a single file. Skips if already exists. Returns True if downloaded."""
    if dest.exists():
        return False
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    try:
        urllib.request.urlretrieve(url, tmp)  # noqa: S310
        tmp.rename(dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return True
