from __future__ import annotations

import torch
import torch.nn as nn

from isoquant.registry import register
from isoquant.techniques.base import Technique
from isoquant.types import EvalContext, named_modules_of_types


@register("technique")
class QuantizeDynamic(Technique):
    """PyTorch dynamic INT8 quantization on Linear (and optional LSTM) layers.

    Uses the built-in `torch.ao.quantization.quantize_dynamic` API. Best as a
    CPU baseline for transformers and MLP-heavy models; convolutions are skipped.
    """

    name = "quantize_dynamic"
    kind = "compressive"
    terminal = True

    def __init__(self, dtype: str = "qint8", include_lstm: bool = False) -> None:
        super().__init__(dtype=dtype, include_lstm=include_lstm)
        self.dtype_name = dtype
        self.include_lstm = include_lstm

    def apply(self, model: nn.Module, ctx: EvalContext) -> nn.Module:
        qtype = getattr(torch, self.dtype_name)
        modules: set[type] = {nn.Linear}
        if self.include_lstm:
            modules.add(nn.LSTM)
        linear_count = len(named_modules_of_types(model, (nn.Linear,)))
        if linear_count == 0:
            raise RuntimeError("quantize_dynamic found no nn.Linear layers to quantize")
        model = model.to("cpu").float().eval()
        return torch.ao.quantization.quantize_dynamic(
            model,
            modules,
            dtype=qtype,
        )
