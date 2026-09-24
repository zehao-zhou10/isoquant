from __future__ import annotations

import torch.nn as nn

from isoquant.registry import register
from isoquant.techniques.base import Technique
from isoquant.types import EvalContext


@register("technique")
class TorchAOInt8(Technique):
    """Weight-only INT8 quantization via torchao, if installed.

    Open source: https://github.com/pytorch/ao
    """

    name = "torchao_int8"
    kind = "compressive"
    terminal = True

    def apply(self, model: nn.Module, ctx: EvalContext) -> nn.Module:
        try:
            from torchao.quantization import int8_weight_only, quantize_
        except ImportError as exc:
            raise RuntimeError(
                "torchao is not installed. `pip install isoquant[ao]` "
                "or omit this technique from the experiment config."
            ) from exc
        model = model.eval()
        quantize_(model, int8_weight_only())
        return model
