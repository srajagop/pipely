"""Write an Ollama Modelfile and optionally register the model."""
from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)

_DEFAULT_TEMPLATE = '{{ if .System }}<|system|>{{ .System }}{{ end }}<|user|>{{ .Prompt }}<|assistant|>{{ .Response }}'


def write_modelfile(
    *,
    out_path: Path,
    gguf_path: Path,
    system_prompt: str | None = None,
    template: str | None = None,
) -> Path:
    lines = [f"FROM {gguf_path.resolve()}"]
    if system_prompt:
        lines.append(f'SYSTEM """{system_prompt}"""')
    if template:
        lines.append(f'TEMPLATE """{template}"""')
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("wrote Modelfile -> %s", out_path)
    return out_path


def register_with_ollama(*, model_name: str, modelfile: Path) -> None:
    if shutil.which("ollama") is None:
        logger.warning("`ollama` not on PATH; skipping register (Modelfile at %s)", modelfile)
        return
    subprocess.run(["ollama", "create", model_name, "-f", str(modelfile)], check=True)
    logger.info("registered ollama model: %s", model_name)
