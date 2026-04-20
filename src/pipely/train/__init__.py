"""Train stage: LoRA fine-tune via a pluggable backend.

Backends are imported lazily so pipely can install without GPU/MLX deps.
Each backend exposes `run(phase_cfg, model_cfg, lora_cfg, output_dir, seed, logger_out)`
and returns a dict of result metrics.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from pipely.config import resolve_path
from pipely.records import Record, summarize_seeds

logger = logging.getLogger(__name__)

_BACKENDS = {"unsloth", "mlx", "hf"}


def _load_backend(name: str):
    if name == "unsloth":
        from pipely.train import unsloth_backend as m
    elif name == "mlx":
        from pipely.train import mlx_backend as m
    elif name == "hf":
        from pipely.train import hf_backend as m
    else:
        raise ValueError(f"train.backend must be one of {sorted(_BACKENDS)}; got {name!r}")
    return m


def train(cfg: dict[str, Any], *, dry_run: bool = False, resume: bool = False) -> dict[str, Any]:
    """Run training phases for each seed. Returns aggregated metrics.

    If `resume=True`, each backend looks for the latest `checkpoint-<step>/`
    under the phase's output_dir and continues from there. Matches the
    `--resume` pattern in localllama/src/scripts/03_train_windows.py.
    """
    workspace = cfg.get("_workspace") or Path.cwd()
    backend_name = cfg.get("backend", "unsloth")
    backend = _load_backend(backend_name)

    model_cfg = cfg.get("model") or {}
    lora_cfg = cfg.get("lora") or {}
    phases = cfg.get("phases") or []
    if not phases:
        raise ValueError("train.phases must contain at least one phase")

    seeds = cfg.get("seeds") or [42]
    output_root = resolve_path(workspace, cfg.get("output_dir", "output/checkpoints"))
    record_root = resolve_path(workspace, cfg.get("record_dir", "records"))

    per_seed: list[dict[str, Any]] = []
    for seed in seeds:
        logger.info("=== train: backend=%s seed=%s resume=%s ===", backend_name, seed, resume)
        tag = f"seed{seed}_resume" if resume else f"seed{seed}"
        record = Record.open(
            root=record_root,
            project=cfg.get("_project_name", workspace.name),
            tag=tag,
            config={"train": _safe_cfg(cfg), "backend": backend_name, "seed": seed, "resume": resume},
        )
        seed_out = output_root / f"seed{seed}"
        seed_out.mkdir(parents=True, exist_ok=True)

        phase_results: dict[str, Any] = {}
        for phase in phases:
            pname = phase.get("name") or "phase"
            logger.info("-- phase %s --", pname)
            if dry_run:
                logger.info("[dry-run] would run phase %s via %s", pname, backend_name)
                phase_results[pname] = {"dry_run": True}
                continue
            result = backend.run(
                phase=phase,
                model=model_cfg,
                lora=lora_cfg,
                output_dir=seed_out / pname,
                seed=int(seed),
                workspace=workspace,
                record_dir=record.dir,
                resume=resume,
            )
            phase_results[pname] = result

        record.finish(phase_results)
        per_seed.append({"seed": seed, "phases": phase_results, "record": str(record.dir)})

    agg = summarize_seeds(per_seed)
    logger.info("train: aggregated %s", agg)
    return {"per_seed": per_seed, "aggregate": agg}


def _safe_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    """Strip internal keys (like `_workspace`) for serialization."""
    return {k: v for k, v in cfg.items() if not k.startswith("_")}
