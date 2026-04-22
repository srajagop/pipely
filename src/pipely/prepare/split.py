"""Shared JSONL read/write + train/val split."""
from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Any, Sequence, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"jsonl not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                logger.warning("jsonl %s line %d: %s", path, i, e)
    logger.info("loaded %d rows from %s", len(rows), path)
    return rows


def save_jsonl(rows: Sequence[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    logger.info("wrote %d rows -> %s", len(rows), path)


def train_val_split(
    items: Sequence[T],
    *,
    train_ratio: float = 0.9,
    seed: int = 42,
) -> tuple[list[T], list[T]]:
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1")
    rng = random.Random(seed)
    shuffled = list(items)
    rng.shuffle(shuffled)
    n_train = int(len(shuffled) * train_ratio)
    # Guarantee at least 1 in each split for tiny datasets.
    if n_train == 0 and shuffled:
        n_train = 1
    if n_train == len(shuffled) and len(shuffled) > 1:
        n_train = len(shuffled) - 1
    return shuffled[:n_train], shuffled[n_train:]
