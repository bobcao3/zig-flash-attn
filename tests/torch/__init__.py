"""PyTorch reference generator, binding verifier, and baseline benchmarker."""

from __future__ import annotations

import sys
from pathlib import Path


def ensure_src_on_path() -> Path | None:
    """Prefer the repository's `src/` directory on `sys.path` when present."""
    src_dir = Path(__file__).resolve().parents[2] / "src"
    if src_dir.is_dir():
        src_str = str(src_dir)
        if src_str not in sys.path:
            sys.path.insert(0, src_str)
        return src_dir
    return None


ensure_src_on_path()

__all__ = ["ensure_src_on_path"]
