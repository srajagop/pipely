"""Pipeline class — thin wrapper that stitches the four stage functions."""
from __future__ import annotations

import logging
from typing import Any

from pipely.config import Config
from pipely.fetch import fetch as _fetch
from pipely.prepare import prepare_data as _prepare_data
from pipely.train import train as _train
from pipely.export import export as _export

logger = logging.getLogger(__name__)


class Pipeline:
    def __init__(self, cfg: Config, *, dry_run: bool = False, resume: bool = False) -> None:
        self.cfg = cfg
        self.dry_run = dry_run
        self.resume = resume

    def fetch(self) -> None:
        if not self.cfg.fetch or self.cfg.fetch.keys() == {"_workspace"}:
            logger.info("fetch: no config, skipping")
            return
        _fetch(self.cfg.fetch, dry_run=self.dry_run)

    def prepare_data(self, mode: str | None = None) -> None:
        if not self.cfg.prepare or self.cfg.prepare.keys() == {"_workspace"}:
            logger.info("prepare: no config, skipping")
            return
        _prepare_data(self.cfg.prepare, mode=mode, dry_run=self.dry_run)

    def train(self) -> dict[str, Any]:
        if not self.cfg.train or self.cfg.train.keys() == {"_workspace"}:
            logger.info("train: no config, skipping")
            return {}
        return _train(self.cfg.train, dry_run=self.dry_run, resume=self.resume)

    def export(self) -> None:
        if not self.cfg.export or self.cfg.export.keys() == {"_workspace"}:
            logger.info("export: no config, skipping")
            return
        _export(self.cfg.export, dry_run=self.dry_run)

    def run_stage(self, stage: str) -> None:
        if stage == "fetch":
            self.fetch()
        elif stage == "prepare":
            self.prepare_data()
        elif stage == "train":
            self.train()
        elif stage == "export":
            self.export()
        else:
            raise ValueError(f"unknown stage: {stage}")

    def run_all(self) -> None:
        self.fetch()
        self.prepare_data()
        self.train()
        self.export()
