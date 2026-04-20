"""Config loading and workspace resolution."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


def resolve_path(workspace: Path, value: str | Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (workspace / p).resolve()


@dataclass
class Config:
    """Parsed pipeline config. Raw section dicts are preserved on each
    attribute so backends can read their own fields without us pre-parsing
    every knob."""

    path: Path
    workspace: Path
    project: dict[str, Any] = field(default_factory=dict)
    fetch: dict[str, Any] = field(default_factory=dict)
    prepare: dict[str, Any] = field(default_factory=dict)
    train: dict[str, Any] = field(default_factory=dict)
    export: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)

    def with_workspace(self) -> dict[str, Any]:
        """Annotate each section dict with `_workspace` so downstream code
        can resolve relative paths without being handed the Config."""
        out: dict[str, dict[str, Any]] = {}
        for key in ("fetch", "prepare", "train", "export"):
            section = dict(getattr(self, key))
            section["_workspace"] = self.workspace
            out[key] = section
        return out


def load_config(path: str | Path) -> Config:
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Pipeline config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Pipeline config must be a mapping: {path}")

    workspace_rel = raw.get("workspace", ".")
    workspace = (path.parent / workspace_rel).resolve()

    cfg = Config(
        path=path,
        workspace=workspace,
        project=dict(raw.get("project") or {}),
        fetch=dict(raw.get("fetch") or {}),
        prepare=dict(raw.get("prepare") or {}),
        train=dict(raw.get("train") or {}),
        export=dict(raw.get("export") or {}),
        raw=raw,
    )

    for section in (cfg.fetch, cfg.prepare, cfg.train, cfg.export):
        section["_workspace"] = workspace
    cfg.project.setdefault("name", path.parent.name)

    logger.debug("loaded config %s (workspace=%s)", path, workspace)
    return cfg
