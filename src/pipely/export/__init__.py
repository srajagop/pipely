"""Export stage: checkpoint -> merged HF weights -> GGUF -> Ollama modelfile.

Each step is optional and controlled by config. GGUF conversion shells out
to llama.cpp's `convert_hf_to_gguf.py` and `llama-quantize`.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from pipely.config import resolve_path
from pipely.export.gguf import convert_to_gguf, quantize_gguf
from pipely.export.ollama import write_modelfile, register_with_ollama

logger = logging.getLogger(__name__)


def export(cfg: dict[str, Any], *, dry_run: bool = False) -> dict[str, Any]:
    workspace = cfg.get("_workspace") or Path.cwd()
    formats = cfg.get("formats") or ["gguf"]

    checkpoint = cfg.get("checkpoint")
    if checkpoint:
        checkpoint = resolve_path(workspace, checkpoint)
    else:
        # Convention: pick the first seed's last phase output.
        train_out = resolve_path(workspace, cfg.get("checkpoint_dir", "output/checkpoints"))
        checkpoint = _pick_latest_checkpoint(train_out)

    if checkpoint is None or not checkpoint.exists():
        raise FileNotFoundError(f"export: checkpoint not found: {checkpoint}")

    results: dict[str, Any] = {"checkpoint": str(checkpoint)}

    if "gguf" in formats:
        out_dir = resolve_path(workspace, cfg.get("output_dir", "output/gguf"))
        out_dir.mkdir(parents=True, exist_ok=True)
        quant = cfg.get("quantization", "q4_K_M")
        llama_cpp_dir = resolve_path(workspace, cfg.get("llama_cpp_dir", "output/llama.cpp"))
        logger.info("export gguf: checkpoint=%s -> %s (quant=%s)", checkpoint, out_dir, quant)
        if not dry_run:
            f16_path = convert_to_gguf(
                checkpoint_dir=checkpoint,
                out_dir=out_dir,
                llama_cpp_dir=llama_cpp_dir,
            )
            quant_path = quantize_gguf(
                f16_path,
                out_dir / f"model-{quant}.gguf",
                quant,
                llama_cpp_dir=llama_cpp_dir,
            )
            results["gguf_path"] = str(quant_path)
            if cfg.get("remove_f16", True) and f16_path.exists():
                f16_path.unlink()
        else:
            results["gguf_path"] = str(out_dir / f"model-{quant}.gguf")

    if cfg.get("ollama") and results.get("gguf_path"):
        ollama_cfg = cfg["ollama"]
        model_name = ollama_cfg.get("model_name", workspace.name)
        modelfile = write_modelfile(
            out_path=Path(results["gguf_path"]).parent / "Modelfile",
            gguf_path=Path(results["gguf_path"]),
            system_prompt=ollama_cfg.get("system_prompt"),
            template=ollama_cfg.get("template"),
        )
        results["modelfile"] = str(modelfile)
        if not dry_run and ollama_cfg.get("register", True):
            register_with_ollama(model_name=model_name, modelfile=modelfile)
            results["ollama_model"] = model_name

    return results


def _pick_latest_checkpoint(root: Path) -> Path | None:
    """Pick the most recent *merged* HF model under the training output tree.

    Prefers directories that look like a full HF checkpoint (`config.json`
    present) over adapter-only dirs. `convert_hf_to_gguf.py` needs the
    merged weights, not the LoRA adapter.
    """
    if not root.is_dir():
        return None
    merged = [p for p in root.rglob("*") if p.is_dir() and (p / "config.json").exists()]
    if merged:
        return max(merged, key=lambda p: p.stat().st_mtime)
    adapters = [p for p in root.rglob("*") if p.is_dir() and (p / "adapter_config.json").exists()]
    if adapters:
        logger.warning(
            "no merged HF checkpoint found under %s — only LoRA adapters. "
            "GGUF conversion requires a merged model (see train backend).",
            root,
        )
    return None
