"""CPT JSONL builder: one file -> one `{"text": ...}` row."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterable

logger = logging.getLogger(__name__)

CODE_HEADER = "### File: {name}\n```{lang}\n{content}\n```"


def _normalize_exts(exts: Iterable[str]) -> frozenset[str]:
    return frozenset(
        (e.lower() if e.startswith(".") else f".{e.lower()}") for e in exts
    )


def _read(p: Path) -> str | None:
    try:
        t = p.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError as e:
        logger.warning("skip read %s: %s", p, e)
        return None
    return t or None


def build_cpt_rows(
    *,
    directory: Path,
    extensions: Iterable[str],
    plain_text_extensions: Iterable[str] = (".md", ".txt"),
    min_chars: int = 50,
    lang_by_ext: dict[str, str] | None = None,
    header_template: str = CODE_HEADER,
) -> list[dict[str, Any]]:
    if not directory.is_dir():
        logger.warning("cpt: directory missing %s", directory)
        return []
    exts = _normalize_exts(extensions)
    plain = _normalize_exts(plain_text_extensions)
    lang_map = {k.lower(): v for k, v in (lang_by_ext or {}).items()}
    rows: list[dict[str, Any]] = []
    for fp in sorted(directory.iterdir()):
        if not fp.is_file() or fp.suffix.lower() not in exts:
            continue
        content = _read(fp)
        if content is None or len(content) < min_chars:
            continue
        suf = fp.suffix.lower()
        if suf in plain:
            text = content
        else:
            lang = lang_map.get(suf, "text")
            text = header_template.format(name=fp.name, lang=lang, content=content)
        rows.append({"text": text})
    logger.info("cpt: %d rows from %s", len(rows), directory)
    return rows
