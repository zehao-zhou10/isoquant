from __future__ import annotations

import torch.nn as nn

from isoquant.registry import register
from isoquant.techniques.base import Technique
from isoquant.types import EvalContext


@register("technique")
class Identity(Technique):
    """No-op copy of whatever nn.Module the in-process runner just built.

    On the llama-server path the scoring baseline is Q4_K_M (``role: reference``),
    not this checkpoint. BF16 is transform input, not the score to beat.
    """

    name = "identity"
    kind = "baseline"

    def apply(self, model: nn.Module, ctx: EvalContext) -> nn.Module:
        return model
