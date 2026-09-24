from __future__ import annotations

import torch.nn as nn

from isoquant.registry import register
from isoquant.techniques.base import Technique
from isoquant.techniques.quant_grid import quantize_linear, set_submodule
from isoquant.types import EvalContext


@register("technique")
class BlockHadamard(Technique):
    """Int4 after a block Walsh-Hadamard rotation of each linear (QuaRot-style).

    The rotation is orthonormal, so ``(x H) (W H)ᵀ = x Wᵀ`` before quantization.
    After it, a spike in one column is spread across the block and the per-row
    grid no longer collapses the rest of the row.

    Block size 128 matches the GDN head dim and divides the 5120 hidden size.
    A layer whose ``in_features`` is not divisible by a power of two at least 2
    is quantized without the rotation.
    """

    name = "block_hadamard"
    kind = "compressive"
    terminal = True

    def __init__(self, block: int = 128, bits: int = 4) -> None:
        super().__init__(block=block, bits=bits)
        self.block = block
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
            raise RuntimeError("block_hadamard found no nn.Linear layers")
        for name, module in named:
            set_submodule(
                model,
                name,
                quantize_linear(module, self.bits, hadamard_block=self.block),
            )
        return model
