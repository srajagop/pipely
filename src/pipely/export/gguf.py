"""GGUF conversion + quantization via llama.cpp CLI tools.

If `llama_cpp_dir` is passed and doesn't exist, we shallow-clone llama.cpp
into it and build `llama-quantize`. Mirrors the behaviour of localllama's
old `04_export_and_run.sh` so the Python flow doesn't regress.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

LLAMA_CPP_URL = "https://github.com/ggerganov/llama.cpp"


def ensure_llama_cpp(llama_cpp_dir: Path) -> Path:
    """Clone llama.cpp if missing; return the directory."""
    if llama_cpp_dir.is_dir() and (llama_cpp_dir / ".git").exists():
        logger.info("llama.cpp already at %s", llama_cpp_dir)
        return llama_cpp_dir
    llama_cpp_dir.parent.mkdir(parents=True, exist_ok=True)
    logger.info("cloning llama.cpp -> %s", llama_cpp_dir)
    subprocess.run(
        ["git", "clone", "--depth=1", LLAMA_CPP_URL, str(llama_cpp_dir)],
        check=True,
    )
    return llama_cpp_dir


def ensure_quantize_binary(llama_cpp_dir: Path) -> Path:
    """Build `llama-quantize` in the llama.cpp checkout if not already built.
    Returns the absolute path to the binary."""
    build_dir = llama_cpp_dir / "build"
    binary = build_dir / "bin" / "llama-quantize"
    if binary.is_file():
        return binary
    logger.info("building llama-quantize in %s", build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    jobs = str(os.cpu_count() or 4)
    subprocess.run(["cmake", ".."], check=True, cwd=str(build_dir))
    subprocess.run(
        ["cmake", "--build", ".", "--target", "llama-quantize", "-j", jobs],
        check=True,
        cwd=str(build_dir),
    )
    if not binary.is_file():
        raise RuntimeError(f"build completed but {binary} not found")
    return binary


def convert_to_gguf(*, checkpoint_dir: Path, out_dir: Path, llama_cpp_dir: Path | None = None) -> Path:
    """Run `convert_hf_to_gguf.py` on a merged HF checkpoint to produce f16 GGUF."""
    convert_script = _find_convert_script(llama_cpp_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    f16_path = out_dir / "model-f16.gguf"

    # Some save flows leave stale shard files beside a merged `model.safetensors`.
    # llama.cpp will ingest every weight file it finds, so stage a consistent view
    # of the checkpoint before conversion.
    with tempfile.TemporaryDirectory(prefix="pipely-gguf-", dir=str(out_dir)) as tmp:
        staged_checkpoint = _stage_checkpoint_for_conversion(checkpoint_dir, Path(tmp))
        cmd = [
            sys.executable, str(convert_script),
            str(staged_checkpoint),
            "--outfile", str(f16_path),
            "--outtype", "f16",
        ]
        logger.info("gguf convert: %s", " ".join(cmd))
        subprocess.run(cmd, check=True)
    return f16_path


def quantize_gguf(f16_path: Path, out_path: Path, quant: str, *, llama_cpp_dir: Path | None = None) -> Path:
    """Run `llama-quantize` to compress the f16 GGUF."""
    quantize_bin = shutil.which("llama-quantize") or shutil.which("quantize")
    if quantize_bin is None and llama_cpp_dir is not None:
        quantize_bin = str(ensure_quantize_binary(llama_cpp_dir))
    if quantize_bin is None:
        raise RuntimeError(
            "`llama-quantize` not found. Set export.llama_cpp_dir so pipely can build it."
        )
    cmd = [quantize_bin, str(f16_path), str(out_path), quant]
    logger.info("gguf quantize: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)
    return out_path


def _find_convert_script(llama_cpp_dir: Path | None) -> Path:
    if llama_cpp_dir is not None:
        ensure_llama_cpp(llama_cpp_dir)
        for name in ("convert_hf_to_gguf.py", "convert-hf-to-gguf.py"):
            p = llama_cpp_dir / name
            if p.is_file():
                return p
    which = shutil.which("convert_hf_to_gguf.py") or shutil.which("convert-hf-to-gguf.py")
    if which:
        return Path(which)
    raise FileNotFoundError(
        "convert_hf_to_gguf.py not found. Set export.llama_cpp_dir in pipeline.yaml"
    )


def _stage_checkpoint_for_conversion(checkpoint_dir: Path, tmp_dir: Path) -> Path:
    staged_dir = tmp_dir / "checkpoint"
    staged_dir.mkdir(parents=True, exist_ok=True)

    has_merged_file = (checkpoint_dir / "model.safetensors").is_file()
    for src in checkpoint_dir.iterdir():
        if not src.is_file():
            continue

        # Prefer the merged single-file checkpoint when present. Sharded leftovers
        # from the original base model can confuse the converter for Gemma models.
        if has_merged_file and src.name.startswith("model-") and src.suffix == ".safetensors":
            continue
        if has_merged_file and src.name == "model.safetensors.index.json":
            continue

        shutil.copy2(src, staged_dir / src.name)

    return staged_dir
