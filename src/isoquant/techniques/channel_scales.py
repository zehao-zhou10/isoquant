from __future__ import annotations

import torch.nn as nn

from isoquant.registry import register
from isoquant.techniques.base import Technique
from isoquant.techniques.quant_grid import quantize_linear, set_submodule
from isoquant.types import EvalContext


@register("technique")
class ChannelScales(Technique):
    """Int4 after dividing out heavy input channels (AWQ, without a calibration set).

    A per-row absmax grid is set by the single largest entry in the row. One
    heavy column then coarsens every other column in that row, and those are
    the columns that carry ordinary token directions. Dividing each input
    channel by its relative norm, quantizing, and multiplying the channel back
    after dequant spends the nibbles on the small weights.

    ``alpha`` is the usual AWQ exponent. ``0`` disables the rescale and leaves
    plain per-row int4. Real AWQ searches ``alpha`` against activation
    magnitudes; column norm is the stand-in when no calibration batch is loaded.
    """

    name = "channel_scales"
    kind = "compressive"
    terminal = True

    def __init__(self, alpha: float = 0.5, bits: int = 4) -> None:
        super().__init__(alpha=alpha, bits=bits)
        self.alpha = alpha
        self.bits = bits

    def apply(self, model: nn.Module, ctx: EvalContext) -> nn.Module:
        del ctx
        model = model.eval()
        named = [
            (name, module)
            for name, module in model.named_modules()
            if name and isinstance(module, nn.Linear)
        ]
        if not named:
            raise RuntimeError("channel_scales found no nn.Linear layers")
        for name, module in named:
            set_submodule(
                model,
                name,
                quantize_linear(module, self.bits, channel_alpha=self.alpha),
            )
        return model
