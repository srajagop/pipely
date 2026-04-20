"""Record: a single dated folder capturing a training run.

Structure (matches parameter-golf/records/* idea):
    records/2026-04-19_myproj_seed42/
        README.md      — human-readable summary
        config.yaml    — frozen train config
        results.json   — per-phase metrics + timing
        train.log      — stdout, written by the backend
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore

logger = logging.getLogger(__name__)


@dataclass
class Record:
    dir: Path
    project: str
    tag: str
    started_at: str
    config: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def open(
        cls,
        *,
        root: Path,
        project: str,
        tag: str,
        config: dict[str, Any],
    ) -> "Record":
        root.mkdir(parents=True, exist_ok=True)
        date = datetime.now().strftime("%Y-%m-%d")
        stamp = f"{date}_{project}_{tag}"
        dir_ = root / stamp
        i = 1
        while dir_.exists():
            dir_ = root / f"{stamp}_{i:02d}"
            i += 1
        dir_.mkdir(parents=True)

        rec = cls(
            dir=dir_,
            project=project,
            tag=tag,
            started_at=datetime.now().isoformat(timespec="seconds"),
            config=config,
        )
        rec._write_config()
        logger.info("record: opened %s", dir_)
        return rec

    def _write_config(self) -> None:
        if yaml is not None:
            (self.dir / "config.yaml").write_text(
                yaml.safe_dump(self.config, sort_keys=False), encoding="utf-8"
            )
        else:
            (self.dir / "config.json").write_text(
                json.dumps(self.config, indent=2, default=str), encoding="utf-8"
            )

    def finish(self, phase_results: dict[str, Any]) -> None:
        results = {
            "project": self.project,
            "tag": self.tag,
            "started_at": self.started_at,
            "finished_at": datetime.now().isoformat(timespec="seconds"),
            "phases": phase_results,
        }
        (self.dir / "results.json").write_text(
            json.dumps(results, indent=2, default=str), encoding="utf-8"
        )
        (self.dir / "README.md").write_text(_render_readme(results, self.config), encoding="utf-8")
        logger.info("record: closed %s", self.dir)


def summarize_seeds(per_seed: list[dict[str, Any]]) -> dict[str, Any]:
    """Given a list of per-seed results, compute mean/std of `train_loss`."""
    losses: list[float] = []
    for entry in per_seed:
        for phase, result in (entry.get("phases") or {}).items():
            if isinstance(result, dict) and result.get("train_loss") is not None:
                losses.append(float(result["train_loss"]))
    if not losses:
        return {"seeds": len(per_seed), "train_loss_mean": None, "train_loss_std": None}
    mean = sum(losses) / len(losses)
    var = sum((x - mean) ** 2 for x in losses) / len(losses)
    return {
        "seeds": len(per_seed),
        "train_loss_mean": round(mean, 6),
        "train_loss_std": round(math.sqrt(var), 6),
    }


def _render_readme(results: dict[str, Any], config: dict[str, Any]) -> str:
    train = (config.get("train") or {})
    phases = train.get("phases") or []
    phase_lines = []
    for p in phases:
        phase_lines.append(
            f"- **{p.get('name', '?')}** — lr={p.get('learning_rate')}, "
            f"bs={p.get('batch_size')}, grad_accum={p.get('grad_accum_steps')}, "
            f"epochs={p.get('epochs')}, wd={p.get('weight_decay')}"
        )

    result_lines = []
    for name, r in (results.get("phases") or {}).items():
        if isinstance(r, dict):
            loss = r.get("train_loss")
            rt = r.get("train_runtime")
            result_lines.append(f"- **{name}**: train_loss={loss}, runtime={rt}s")

    techniques: list[str] = []
    for p in phases:
        if p.get("warmdown"):
            techniques.append(f"linear LR warmdown (final_fraction={p['warmdown'].get('final_fraction')})")
        if p.get("ema"):
            techniques.append(f"weight EMA (decay={p['ema'].get('decay')})")
        if p.get("weight_decay") and float(p["weight_decay"]) > 0.05:
            techniques.append(f"high WD={p['weight_decay']} (parameter-golf baseline)")
    techniques = list(dict.fromkeys(techniques))

    parts = [
        f"# Record: {results['project']} / {results['tag']}",
        "",
        f"Started: {results['started_at']}  ",
        f"Finished: {results['finished_at']}  ",
        f"Backend: {config.get('backend')}, seed: {config.get('seed')}",
        "",
        "## Phases",
        *(phase_lines or ["- (none configured)"]),
        "",
        "## Results",
        *(result_lines or ["- (none)"]),
        "",
    ]
    if techniques:
        parts += ["## Techniques applied", *(f"- {t}" for t in techniques), ""]
    parts += [
        "## Config",
        "",
        "See `config.yaml` (frozen snapshot) and `results.json` (metrics).",
    ]
    return "\n".join(parts)
