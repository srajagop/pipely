"""Fetch stage: pull raw data from sources into a single `raw_dir`.

Source types:
  - `github`:    clone a repo (shallow by default).
  - `copy_file`: copy a single local file into `raw_dir`.
  - `files`:     copy files matching a glob from a source directory.
  - `extract_code`: flatten matching files out of all repos under `raw_dir/repos`.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from pipely.config import resolve_path
from pipely.fetch.github import clone_repo, extract_code_from_repos
from pipely.fetch.files import copy_file, copy_tree

logger = logging.getLogger(__name__)


def fetch(cfg: dict[str, Any], *, dry_run: bool = False) -> None:
    """Run the fetch stage from a config dict.

    The dict must include `raw_dir` and a `sources` list. Relative paths
    are resolved against `cfg["_workspace"]` if present, else cwd.
    """
    workspace = cfg.get("_workspace") or Path.cwd()
    if "raw_dir" not in cfg:
        raise ValueError("fetch.raw_dir is required")
    raw_dir = resolve_path(workspace, cfg["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    sources = cfg.get("sources") or []
    if not sources:
        logger.warning("fetch: no sources configured")
        return

    logger.info("fetch: raw_dir=%s, %d sources", raw_dir, len(sources))
    for i, src in enumerate(sources, 1):
        if not isinstance(src, dict):
            raise TypeError(f"fetch.sources[{i-1}] must be a mapping")
        stype = src.get("type")
        logger.info("fetch[%d/%d] type=%s", i, len(sources), stype)
        if dry_run:
            continue

        if stype == "github":
            clone_repo(
                repo=src.get("repo") or src.get("github") or src.get("url"),
                dest_root=raw_dir / src.get("dest_subdir", "repos"),
                branch=src.get("branch"),
                depth=int(src.get("depth", 1)),
                dest_name=src.get("dest"),
                timeout_sec=int(src.get("timeout_sec", 120)),
            )
        elif stype == "copy_file":
            copy_file(
                source=resolve_path(workspace, src["source"]),
                dest=raw_dir / src.get("dest", Path(src["source"]).name),
                overwrite=bool(src.get("overwrite", False)),
            )
        elif stype == "files":
            copy_tree(
                source=resolve_path(workspace, src["source"]),
                dest_dir=raw_dir / src.get("dest_subdir", "files"),
                pattern=src.get("pattern", "**/*"),
                extensions=src.get("extensions"),
                skip_existing=bool(src.get("skip_existing", True)),
            )
        elif stype == "extract_code":
            extract_code_from_repos(
                repos_dir=raw_dir / src.get("repos_subdir", "repos"),
                out_dir=raw_dir / src.get("dest_subdir", "code"),
                extensions=tuple(src.get("extensions") or [".md"]),
                min_chars=int(src.get("min_chars", 50)),
            )
        else:
            raise ValueError(f"unknown fetch source type: {stype!r}")
