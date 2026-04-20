"""Exponential moving average of trainable parameters.

Parameter-golf used EMA decay ~0.9965 on pretraining. For LoRA fine-tuning
we EMA only the adapter params, which is cheap and can smooth out noisy
short-horizon runs.

Framework-agnostic: just takes a list of (name, param) and keeps a shadow
buffer keyed by name. Backends own the step() calls and swap-in at eval.
"""
from __future__ import annotations

import copy
from typing import Any, Iterable


class WeightEMA:
    def __init__(self, named_params: Iterable[tuple[str, Any]], *, decay: float = 0.9965):
        if not 0.0 < decay < 1.0:
            raise ValueError("ema decay must be in (0, 1)")
        self.decay = decay
        self.shadow: dict[str, Any] = {}
        for name, p in named_params:
            self.shadow[name] = self._clone(p)

    @staticmethod
    def _clone(p: Any) -> Any:
        if hasattr(p, "detach") and hasattr(p, "clone"):
            return p.detach().clone()
        return copy.deepcopy(p)

    def step(self, named_params: Iterable[tuple[str, Any]]) -> None:
        d = self.decay
        for name, p in named_params:
            s = self.shadow.get(name)
            if s is None:
                self.shadow[name] = self._clone(p)
                continue
            if hasattr(s, "mul_") and hasattr(p, "detach"):
                s.mul_(d).add_(p.detach(), alpha=1 - d)
            else:
                self.shadow[name] = d * s + (1 - d) * p

    def apply_to(self, named_params: Iterable[tuple[str, Any]]) -> dict[str, Any]:
        """Temporarily replace params with shadow weights. Returns backup for restore()."""
        backup: dict[str, Any] = {}
        for name, p in named_params:
            s = self.shadow.get(name)
            if s is None:
                continue
            if hasattr(p, "data") and hasattr(s, "data"):
                backup[name] = p.data.clone()
                p.data.copy_(s.data)
            else:
                backup[name] = copy.deepcopy(p)
        return backup
