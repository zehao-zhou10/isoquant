from __future__ import annotations

import torch.nn as nn

from isoquant.registry import register
from isoquant.techniques.base import Technique
from isoquant.types import EvalContext


@register("technique")
class LlamaModel(Technique):
    """Select a llama-server model preset to evaluate (no in-process transform).

    Use role=original for the FP16/BF16 reference, role=reference for standard
    quantizations, and role=candidate for experimental transforms.
    """

    name = "llama_model"
    # Selects a served model; it performs no transform, so nothing may run after it.
    terminal = True

    def __init__(self, model: str, role: str = "candidate") -> None:
        super().__init__(model=model, role=role)
        self.model_id = model
        self.role = role

    def apply(self, model: nn.Module, ctx: EvalContext) -> nn.Module:
        del ctx
        return model
