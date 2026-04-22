"""Prepare stage: raw -> JSONL (CPT + SFT)."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from pipely.config import resolve_path
from pipely.prepare.cpt import build_cpt_rows
from pipely.prepare.sft import (
    build_sft_from_csv,
    build_sft_from_files,
)
from pipely.prepare.split import load_jsonl, save_jsonl, train_val_split

logger = logging.getLogger(__name__)


def prepare_data(
    cfg: dict[str, Any],
    *,
    mode: str | None = None,
    dry_run: bool = False,
) -> None:
    """Build JSONL(s) from config. `mode` restricts to `cpt` or `sft`; default runs both if configured."""
    workspace = cfg.get("_workspace") or Path.cwd()
    if "processed_dir" not in cfg:
        raise ValueError("prepare.processed_dir is required")
    processed = resolve_path(workspace, cfg["processed_dir"])
    processed.mkdir(parents=True, exist_ok=True)

    do_cpt = (mode in (None, "cpt")) and cfg.get("cpt")
    do_sft = (mode in (None, "sft")) and cfg.get("sft")

    if do_cpt:
        _run_cpt(cfg["cpt"], processed, workspace, dry_run=dry_run)
    if do_sft:
        _run_sft(cfg["sft"], processed, workspace, dry_run=dry_run)
    if not do_cpt and not do_sft:
        logger.info("prepare: nothing to do (mode=%s, cpt=%s, sft=%s)",
                    mode, bool(cfg.get("cpt")), bool(cfg.get("sft")))


def _normalize_sources(cfg_section: dict[str, Any]) -> list[dict[str, Any]]:
    """Accept both singular `source:` and plural `sources:` config keys.

    Backward compat: if `source` (singular) exists, wrap it in a list.
    If `sources` (plural) exists, use it directly.
    Also handles the legacy CPT config shape (code_dir/docs_dir keys).
    """
    if "sources" in cfg_section:
        sources = cfg_section["sources"]
        if isinstance(sources, list):
            return sources
        return [sources]
    if "source" in cfg_section:
        src = cfg_section["source"]
        if isinstance(src, list):
            return src
        return [src]
    return []


def _run_cpt(cpt: dict[str, Any], processed: Path, workspace: Path, *, dry_run: bool) -> None:
    sources = _normalize_sources(cpt)

    # Legacy: code_dir / docs_dir keys → synthesize sources
    if not sources:
        for key in ("code_dir", "docs_dir"):
            if cpt.get(key):
                sources.append({
                    "type": "files",
                    "path": cpt[key],
                    "extensions": cpt.get("extensions", [".md", ".txt"]),
                })

    rows: list[dict[str, Any]] = []
    min_chars = int(cpt.get("min_chars", 50))
    lang_by_ext = {str(k).lower(): str(v) for k, v in (cpt.get("lang_by_ext") or {}).items()}

    for src in sources:
        stype = src.get("type", "files")

        if stype == "jsonl":
            path = resolve_path(workspace, src["path"])
            rows.extend(load_jsonl(path))

        elif stype == "files":
            path = resolve_path(workspace, src.get("path", ""))
            exts = src.get("extensions") or cpt.get("extensions") or [".md", ".txt"]
            plain = src.get("plain_text_extensions") or cpt.get("plain_text_extensions") or [".md", ".txt"]
            rows.extend(
                build_cpt_rows(
                    directory=path,
                    extensions=exts,
                    plain_text_extensions=plain,
                    min_chars=min_chars,
                    lang_by_ext=lang_by_ext,
                )
            )
        else:
            raise ValueError(f"cpt source type must be one of (files, jsonl), got {stype!r}")

    output = cpt.get("output", "dataset_cpt.jsonl")
    if not rows:
        logger.warning("cpt: 0 rows produced (sources=%d)", len(sources))
        return
    if dry_run:
        logger.info("cpt [dry]: would write %d rows -> %s", len(rows), processed / output)
        return
    save_jsonl(rows, processed / output)


def _run_sft(sft: dict[str, Any], processed: Path, workspace: Path, *, dry_run: bool) -> None:
    sources = _normalize_sources(sft)

    # Legacy: single source with top-level template
    if not sources:
        raise ValueError("sft.source or sft.sources is required")

    # Top-level template used as default for csv/files sources that don't specify their own
    default_template = sft.get("template") or {}

    rows: list[dict[str, Any]] = []

    for src in sources:
        stype = src.get("type")

        if stype == "jsonl":
            path = resolve_path(workspace, src["path"])
            rows.extend(load_jsonl(path))

        elif stype == "csv":
            template = src.get("template") or default_template
            if not template.get("user") or not template.get("assistant"):
                raise ValueError("sft csv source requires template.user and template.assistant")
            rows.extend(
                build_sft_from_csv(
                    csv_path=resolve_path(workspace, src["path"]),
                    system=template.get("system"),
                    user_template=template["user"],
                    assistant_template=template["assistant"],
                    column_filter=src.get("where"),
                )
            )

        elif stype == "files":
            template = src.get("template") or default_template
            if not template.get("user") or not template.get("assistant"):
                raise ValueError("sft files source requires template.user and template.assistant")
            rows.extend(
                build_sft_from_files(
                    directory=resolve_path(workspace, src["path"]),
                    extensions=src.get("extensions") or [".md", ".txt"],
                    min_chars=int(src.get("min_chars", 80)),
                    system=template.get("system"),
                    user_template=template["user"],
                    assistant_template=template["assistant"],
                )
            )

        else:
            raise ValueError(f"sft source type must be one of (csv, files, jsonl), got {stype!r}")

    if not rows:
        logger.warning("sft: 0 rows produced")
        return

    train_ratio = float(sft.get("train_ratio", 0.9))
    seed = int(sft.get("seed", 42))
    train_rows, val_rows = train_val_split(rows, train_ratio=train_ratio, seed=seed)
    train_out = sft.get("train_output", "dataset_sft_train.jsonl")
    val_out = sft.get("val_output", "dataset_sft_val.jsonl")

    if dry_run:
        logger.info("sft [dry]: would write train=%d val=%d", len(train_rows), len(val_rows))
        return
    save_jsonl(train_rows, processed / train_out)
    save_jsonl(val_rows, processed / val_out)
