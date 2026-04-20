"""Learning-rate schedules.

Ideas from parameter-golf (record 2026-04-09 SP8192): linear warmdown from
the main LR to zero over the final `final_fraction` of training. Combined
with a short warmup this gives a trapezoid LR curve that consistently
outperforms cosine for short-horizon runs.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LRSchedule:
    base_lr: float
    total_steps: int
    warmup_steps: int = 0
    warmdown_type: str = "none"   # "linear" | "none"
    warmdown_final_fraction: float = 0.0  # fraction of training spent warming down

    def lr_at(self, step: int) -> float:
        if self.total_steps <= 0:
            return self.base_lr
        step = max(0, min(step, self.total_steps))
        # Warmup: linear 0 -> base_lr over warmup_steps
        if step < self.warmup_steps:
            return self.base_lr * (step + 1) / max(1, self.warmup_steps)
        # Warmdown: linear base_lr -> 0 over final_fraction of total_steps
        if self.warmdown_type == "linear" and self.warmdown_final_fraction > 0:
            warmdown_start = int(self.total_steps * (1 - self.warmdown_final_fraction))
            if step >= warmdown_start:
                remaining = self.total_steps - step
                span = max(1, self.total_steps - warmdown_start)
                return self.base_lr * (remaining / span)
        return self.base_lr

    def as_hf_lambda(self):
        """Return a function suitable for `transformers.get_scheduler` / LambdaLR."""
        def _fn(current_step: int) -> float:
            return self.lr_at(current_step) / self.base_lr if self.base_lr else 1.0
        return _fn


def build_from_cfg(phase: dict, total_steps: int) -> LRSchedule:
    warmdown = phase.get("warmdown") or {}
    return LRSchedule(
        base_lr=float(phase.get("learning_rate", 2e-4)),
        total_steps=int(total_steps),
        warmup_steps=int(phase.get("warmup_steps", 0)),
        warmdown_type=str(warmdown.get("type", "none")),
        warmdown_final_fraction=float(warmdown.get("final_fraction", 0.0)),
    )
