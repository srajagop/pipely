"""Flat-file fetch helpers (copy one file, copy a tree by glob)."""
from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Iterable

logger = logging.getLogger(__name__)


def copy_file(*, source: Path, dest: Path, overwrite: bool = False) -> Path:
    if not source.is_file():
        raise FileNotFoundError(f"copy_file source not found: {source}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not overwrite:
        logger.info("[skip] %s already at %s", source.name, dest)
        return dest
    shutil.copy2(source, dest)
    logger.info("[copy] %s -> %s", source, dest)
    return dest


def _iter(src: Path, pattern: str) -> Iterable[Path]:
    if pattern in ("**/*", "**/*.*"):
        return (p for p in src.rglob("*") if p.is_file())
    return (p for p in src.glob(pattern) if p.is_file())


def copy_tree(
    *,
    source: Path,
    dest_dir: Path,
    pattern: str = "**/*",
    extensions: list[str] | None = None,
    skip_existing: bool = True,
) -> int:
    if not source.is_dir():
        logger.warning("copy_tree: source missing: %s", source)
        return 0
    dest_dir.mkdir(parents=True, exist_ok=True)
    exts = None
    if extensions is not None:
        exts = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}
    count = 0
    for f in sorted(_iter(source, pattern)):
        if exts is not None and f.suffix.lower() not in exts:
            continue
        rel = f.relative_to(source)
        flat = str(rel).replace("/", "_").replace("\\", "_")
        dest = dest_dir / flat
        if skip_existing and dest.exists():
            continue
        shutil.copy2(f, dest)
        count += 1
    logger.info("copy_tree: %d files -> %s (from %s)", count, dest_dir, source)
    return count
