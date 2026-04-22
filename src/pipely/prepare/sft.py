"""SFT JSONL builder: ShareGPT-style `{"conversations": [...]}` rows.

Supports three source types:
  - csv: one row per CSV line. Template placeholders use column names.
  - files: one row per file. Placeholders: `path`, `name`, `content`.
  - jsonl: load pre-existing ShareGPT-format JSONL as-is (handwritten pairs, etc.).
"""
from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any, Iterable

logger = logging.getLogger(__name__)


def sharegpt_row(system: str | None, user: str, assistant: str) -> dict[str, Any]:
    conv: list[dict[str, str]] = []
    if system:
        conv.append({"role": "system", "content": system})
    conv.append({"role": "user", "content": user})
    conv.append({"role": "assistant", "content": assistant})
    return {"conversations": conv}


def _matches_filter(row: dict[str, str], where: dict[str, Any] | None) -> bool:
    if not where:
        return True
    for key, expected in where.items():
        actual = row.get(key, "")
        if isinstance(expected, list):
            if actual not in expected:
                return False
        else:
            if actual != expected:
                return False
    return True


def build_sft_from_csv(
    *,
    csv_path: Path,
    system: str | None,
    user_template: str,
    assistant_template: str,
    column_filter: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"csv not found: {csv_path}")
    rows: list[dict[str, Any]] = []
    skipped_filter = 0
    skipped_format = 0
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"csv has no header row: {csv_path}")
        for raw in reader:
            row = {k: (v or "").strip() for k, v in raw.items() if k is not None}
            if not _matches_filter(row, column_filter):
                skipped_filter += 1
                continue
            try:
                user = user_template.format(**row)
                assistant = assistant_template.format(**row)
            except KeyError as e:
                skipped_format += 1
                logger.debug("csv row missing %s; skipping", e)
                continue
            rows.append(sharegpt_row(system, user, assistant))
    logger.info(
        "sft/csv: %d rows from %s (filtered=%d, template-miss=%d)",
        len(rows), csv_path, skipped_filter, skipped_format,
    )
    return rows


def _iter_files(directory: Path, extensions: Iterable[str]) -> list[Path]:
    exts = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}
    return sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in exts)


def build_sft_from_files(
    *,
    directory: Path,
    extensions: Iterable[str],
    min_chars: int,
    system: str | None,
    user_template: str,
    assistant_template: str,
) -> list[dict[str, Any]]:
    if not directory.is_dir():
        logger.warning("sft/files: directory missing %s", directory)
        return []
    rows: list[dict[str, Any]] = []
    for fp in _iter_files(directory, extensions):
        try:
            content = fp.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError as e:
            logger.warning("skip read %s: %s", fp, e)
            continue
        if len(content) < min_chars:
            continue
        ctx = {"path": str(fp), "name": fp.name, "content": content}
        try:
            user = user_template.format(**ctx)
            assistant = assistant_template.format(**ctx)
        except KeyError as e:
            logger.warning("template missing %s; skipping %s", e, fp)
            continue
        rows.append(sharegpt_row(system, user, assistant))
    logger.info("sft/files: %d rows from %s", len(rows), directory)
    return rows
