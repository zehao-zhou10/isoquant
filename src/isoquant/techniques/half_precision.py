from __future__ import annotations

import torch.nn as nn

from isoquant.registry import register
from isoquant.techniques.base import Technique
from isoquant.types import EvalContext


@register("technique")
class HalfPrecision(Technique):
    """Cast floating-point weights to float16 (halves dense memory)."""

    name = "half_precision"
    kind = "compressive"

    def apply(self, model: nn.Module, ctx: EvalContext) -> nn.Module:
        del ctx
        return model.half().eval()
