"""Unsloth / HuggingFace SFTTrainer backend (Windows / Linux CUDA).

This module imports heavy deps lazily inside `run()` so pipely itself stays
installable on CPU-only machines.
"""
from __future__ import annotations

import logging
import shutil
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
        from unsloth import FastLanguageModel
        from datasets import load_dataset
        from trl import SFTTrainer, SFTConfig
    except ImportError as e:
        raise RuntimeError(
            "Unsloth backend requires `unsloth`, `datasets`, `trl`. "
            "Install per https://unsloth.ai/docs/get-started/install"
        ) from e

    output_dir.mkdir(parents=True, exist_ok=True)

    model_name = model.get("name") or "unsloth/Qwen3.5-4B"
    max_seq = int(model.get("max_seq_length", 2048))
    chat_template = model.get("chat_template")

    base, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq,
        dtype=None,
        load_in_4bit=bool(model.get("load_in_4bit", True)),
    )
    base = FastLanguageModel.get_peft_model(
        base,
        r=int(lora.get("r", 16)),
        lora_alpha=int(lora.get("alpha", 16)),
        lora_dropout=float(lora.get("dropout", 0.0)),
        target_modules=list(lora.get("target_modules") or [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]),
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=seed,
        max_seq_length=max_seq,
    )
    if chat_template:
        from unsloth.chat_templates import get_chat_template
        tokenizer = get_chat_template(tokenizer, chat_template=chat_template)

    data_path = workspace / phase["data"] if not Path(phase["data"]).is_absolute() else Path(phase["data"])
    ds = load_dataset("json", data_files=str(data_path), split="train")

    # If rows are ShareGPT `{"conversations": [...]}`, map to `text` via the chat template.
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
        lr_scheduler_type="constant" if schedule.warmdown_type == "linear" else "linear",
        seed=seed,
        packing=bool(phase.get("packing", False)),
        max_seq_length=max_seq,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=base,
        tokenizer=tokenizer,
        train_dataset=ds,
        args=sft_config,
    )

    # If warmdown configured, replace scheduler with the pipely LR lambda.
    if schedule.warmdown_type == "linear":
        import torch
        lr_lambda = schedule.as_hf_lambda()
        trainer.create_optimizer()
        trainer.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(trainer.optimizer, lr_lambda)

    ema = _maybe_init_ema(base, phase)

    resume_checkpoint = find_last_checkpoint(output_dir) if resume else None
    if resume_checkpoint:
        logger.info("resuming from %s", resume_checkpoint)
    train_result = trainer.train(resume_from_checkpoint=resume_checkpoint)
    if ema is not None:
        ema.apply_to(_adapter_named_params(base))

    adapter_dir = output_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    # Merge LoRA into the base model so `convert_hf_to_gguf.py` can consume it.
    # Unsloth exposes `save_pretrained_merged` for this; we save as 16-bit so the
    # subsequent llama.cpp quantizer can target any q*_K_M format.
    merged_dir = output_dir / "merged"
    save_method = phase.get("merge_method", "merged_16bit")
    try:
        if merged_dir.exists():
            shutil.rmtree(merged_dir)
        base.save_pretrained_merged(str(merged_dir), tokenizer, save_method=save_method)
    except AttributeError:
        logger.warning("model lacks save_pretrained_merged; skipping merge (export will fail)")
        merged_dir = None

    metrics = getattr(train_result, "metrics", {}) or {}
    (record_dir / "train.log").write_text(f"phase {phase.get('name')} seed {seed}\n{metrics}\n", encoding="utf-8")
    return {
        "adapter_dir": str(adapter_dir),
        "merged_dir": str(merged_dir) if merged_dir else None,
        "output_dir": str(merged_dir or adapter_dir),
        "train_loss": metrics.get("train_loss"),
        "train_runtime": metrics.get("train_runtime"),
    }


def _adapter_named_params(model):
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


def _maybe_init_ema(model, phase: dict[str, Any]):
    ema_cfg = phase.get("ema") or {}
    if not ema_cfg:
        return None
    from pipely.train.ema import WeightEMA
    logger.info("enabling weight EMA (decay=%s)", ema_cfg.get("decay", 0.9965))
    return WeightEMA(_adapter_named_params(model), decay=float(ema_cfg.get("decay", 0.9965)))
