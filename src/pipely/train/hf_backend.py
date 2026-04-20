"""Vanilla HuggingFace + PEFT backend (Linux CUDA, no Unsloth).

Used when Unsloth isn't available (e.g. CUDA-but-not-RTX). Same SFTTrainer
plumbing minus Unsloth's kernel tricks.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from pipely.train.checkpoint import find_last_checkpoint
from pipely.train.schedule import build_from_cfg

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
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import LoraConfig, get_peft_model
        from datasets import load_dataset
        from trl import SFTTrainer, SFTConfig
    except ImportError as e:
        raise RuntimeError(
            "hf backend requires `transformers datasets peft trl torch`. "
            "Install via `pip install -e /home/santa/aworkspace/pipely[cuda]`."
        ) from e

    output_dir.mkdir(parents=True, exist_ok=True)

    model_name = model.get("name") or "google/gemma-3-4b-it"
    max_seq = int(model.get("max_seq_length", 2048))

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    base = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        device_map="auto",
    )

    lora_cfg = LoraConfig(
        r=int(lora.get("r", 16)),
        lora_alpha=int(lora.get("alpha", 16)),
        lora_dropout=float(lora.get("dropout", 0.0)),
        target_modules=list(lora.get("target_modules") or [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model_peft = get_peft_model(base, lora_cfg)

    data_path = workspace / phase["data"] if not Path(phase["data"]).is_absolute() else Path(phase["data"])
    ds = load_dataset("json", data_files=str(data_path), split="train")
    if "conversations" in ds.column_names:
        def _apply(b):
            return {"text": tokenizer.apply_chat_template(b["conversations"], tokenize=False, add_generation_prompt=False)}
        ds = ds.map(_apply, remove_columns=[c for c in ds.column_names if c != "text"])

    total_steps_est = max(1, len(ds) // max(1, int(phase.get("batch_size", 2)) * int(phase.get("grad_accum_steps", 1))))
    total_steps_est *= int(phase.get("epochs", 1))
    schedule = build_from_cfg(phase, total_steps=total_steps_est)

    sft_config = SFTConfig(
        output_dir=str(output_dir),
        per_device_train_batch_size=int(phase.get("batch_size", 2)),
        gradient_accumulation_steps=int(phase.get("grad_accum_steps", 4)),
        warmup_steps=int(phase.get("warmup_steps", 0)),
        num_train_epochs=int(phase.get("epochs", 1)),
        learning_rate=schedule.base_lr,
        weight_decay=float(phase.get("weight_decay", 0.01)),
        logging_steps=int(phase.get("logging_steps", 10)),
        save_steps=int(phase.get("save_steps", 200)),
        seed=seed,
        packing=bool(phase.get("packing", False)),
        max_seq_length=max_seq,
        report_to="none",
        bf16=True,
    )

    trainer = SFTTrainer(
        model=model_peft,
        tokenizer=tokenizer,
        train_dataset=ds,
        args=sft_config,
    )

    if schedule.warmdown_type == "linear":
        import torch as _torch
        lr_lambda = schedule.as_hf_lambda()
        trainer.create_optimizer()
        trainer.lr_scheduler = _torch.optim.lr_scheduler.LambdaLR(trainer.optimizer, lr_lambda)

    resume_checkpoint = find_last_checkpoint(output_dir) if resume else None
    if resume_checkpoint:
        logger.info("resuming from %s", resume_checkpoint)
    result = trainer.train(resume_from_checkpoint=resume_checkpoint)

    adapter_dir = output_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    # Merge LoRA weights into the base model so export sees a full HF checkpoint.
    merged_dir = output_dir / "merged"
    try:
        merged = model_peft.merge_and_unload()
        merged.save_pretrained(str(merged_dir))
        tokenizer.save_pretrained(str(merged_dir))
    except Exception as e:  # noqa: BLE001
        logger.warning("merge_and_unload failed (%s); merged export skipped", e)
        merged_dir = None

    metrics = getattr(result, "metrics", {}) or {}
    (record_dir / "train.log").write_text(f"phase {phase.get('name')} seed {seed}\n{metrics}\n", encoding="utf-8")
    return {
        "adapter_dir": str(adapter_dir),
        "merged_dir": str(merged_dir) if merged_dir else None,
        "output_dir": str(merged_dir or adapter_dir),
        "train_loss": metrics.get("train_loss"),
        "train_runtime": metrics.get("train_runtime"),
    }
