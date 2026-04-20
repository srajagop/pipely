"""Checkpoint discovery — matches localllama/src/scripts/03_train_windows.py:find_last_checkpoint."""
from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def find_last_checkpoint(output_dir: Path) -> str | None:
    """Return the path to the highest-numbered `checkpoint-<step>/` subdir, or None."""
    if not output_dir.exists():
        return None
    checkpoints = sorted(
        (d for d in output_dir.iterdir() if d.is_dir() and d.name.startswith("checkpoint-")),
        key=lambda d: int(d.name.split("-")[-1]),
    )
    return str(checkpoints[-1]) if checkpoints else None
