"""PyTorch reference generator, binding verifier, and baseline benchmarker."""

from __future__ import annotations

import sys
from pathlib import Path


def ensure_python_on_path() -> Path | None:
    """Prefer the repository's `python/` directory on `sys.path` when present."""
    python_dir = Path(__file__).resolve().parents[2] / "python"
    if python_dir.is_dir():
        python_str = str(python_dir)
        if python_str not in sys.path:
            sys.path.insert(0, python_str)
        return python_dir
    return None


ensure_python_on_path()

__all__ = ["ensure_python_on_path"]
