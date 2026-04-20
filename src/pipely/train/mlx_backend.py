"""MLX backend (Mac / Apple Silicon).

Shells out to `mlx_lm.lora` — matching the existing `03_train_mac.sh` flow
in localllama. The backend writes the JSONL data and config in the layout
mlx-lm expects, then runs the CLI.
"""
from __future__ import annotations

import json
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def run(
    *,
    phase: dict[str, Any],
    model: dict[str, Any],
    lora: dict[str, Any],
    output_dir: Path,
    seed: int,
    workspace: Path,
    record_dir: Path,
    resume: bool = False,
) -> dict[str, Any]:
    if shutil.which("mlx_lm.lora") is None:
        raise RuntimeError(
            "mlx backend requires `mlx_lm` on PATH. Install: `pip install mlx-lm`"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = output_dir / "mlx_data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # mlx_lm expects train.jsonl / valid.jsonl / test.jsonl in a directory.
    src_train = workspace / phase["data"] if not Path(phase["data"]).is_absolute() else Path(phase["data"])
    src_val = phase.get("val_data")
    src_val = (workspace / src_val) if src_val and not Path(src_val).is_absolute() else (Path(src_val) if src_val else None)

    _stage_jsonl(src_train, data_dir / "train.jsonl")
    if src_val and Path(src_val).is_file():
        _stage_jsonl(Path(src_val), data_dir / "valid.jsonl")

    adapter_dir = output_dir / "adapters"
    cmd = [
        "mlx_lm.lora",
        "--model", model.get("name", "mlx-community/gemma-3-4b-it-4bit"),
        "--train",
        "--data", str(data_dir),
        "--adapter-path", str(adapter_dir),
        "--iters", str(phase.get("iters", phase.get("epochs", 1) * 300)),
        "--batch-size", str(phase.get("batch_size", 2)),
        "--learning-rate", str(phase.get("learning_rate", 2e-4)),
        "--seed", str(seed),
        "--max-seq-length", str(model.get("max_seq_length", 2048)),
    ]
    if lora.get("r"):
        cmd += ["--num-layers", str(lora.get("r"))]
    # Resume: reuse the previously-saved adapter as starting weights.
    # Mirrors localllama/src/scripts/03_train_mac.sh (--resume-adapter-file).
    if resume:
        prior = adapter_dir / "adapters.safetensors"
        if prior.is_file():
            logger.info("resuming from %s", prior)
            cmd += ["--resume-adapter-file", str(prior)]
        else:
            logger.warning("resume requested but no adapters.safetensors under %s — starting fresh", adapter_dir)
    logger.info("mlx: %s", " ".join(cmd))

    log_path = record_dir / "train.log"
    with log_path.open("w", encoding="utf-8") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)

    return {"output_dir": str(adapter_dir), "backend": "mlx"}


def _stage_jsonl(src: Path, dst: Path) -> None:
    """Copy JSONL to mlx location. If rows are ShareGPT `conversations`,
    pass through (mlx_lm understands that schema); else copy as-is."""
    if not src.is_file():
        raise FileNotFoundError(f"training data not found: {src}")
    # Quick sanity check by reading first line
    with src.open("r", encoding="utf-8") as f:
        first = f.readline().strip()
    if first:
        try:
            row = json.loads(first)
            if "conversations" not in row and "text" not in row and "prompt" not in row:
                logger.warning(
                    "mlx: first row has neither 'conversations' nor 'text'; mlx_lm may reject: %s",
                    list(row.keys()),
                )
        except json.JSONDecodeError:
            pass
    shutil.copy2(src, dst)
