from __future__ import annotations

import torch.nn as nn

from isoquant.registry import register
from isoquant.techniques.base import Technique
from isoquant.techniques.protect_gates import bits_for
from isoquant.techniques.quant_grid import quantize_linear, set_submodule
from isoquant.types import EvalContext


@register("technique")
class HybridQ4(Technique):
    """The compressive candidate: accurate recurrence, incoherent int4 everywhere else.

    ``incoherence`` is ``hadamard`` or ``channel``. It is applied only to layers
    that land on the int4 grid. Decay and write projections, and the lm_head,
    stay int8. Conv, ``A_log``, ``dt_bias``, and RMSNorm weights are not linears,
    so this pass does not touch them.

    Export the resulting state to GGUF and score it with ``llama_model`` against
    Q4_K_M. This class does not call llama-server.
    """

    name = "hybrid_q4"
    kind = "compressive"
    terminal = True

    def __init__(
        self,
        incoherence: str = "hadamard",
        hadamard_block: int = 128,
        channel_alpha: float = 0.5,
        protect_output_gate: bool = False,
    ) -> None:
        super().__init__(
            incoherence=incoherence,
            hadamard_block=hadamard_block,
            channel_alpha=channel_alpha,
            protect_output_gate=protect_output_gate,
        )
        if incoherence not in ("hadamard", "channel", "none"):
            raise ValueError("incoherence must be 'hadamard', 'channel', or 'none'")
        self.incoherence = incoherence
        self.hadamard_block = hadamard_block
        self.channel_alpha = channel_alpha
        self.protect_output_gate = protect_output_gate

    def apply(self, model: nn.Module, ctx: EvalContext) -> nn.Module:
        del ctx
        model = model.eval()
        named = [
            (name, module)
            for name, module in model.named_modules()
            if name and isinstance(module, nn.Linear)
        ]
        if not named:
            raise RuntimeError("hybrid_q4 found no nn.Linear layers")
        for name, module in named:
            bits = bits_for(name, self.protect_output_gate)
            hadamard = self.hadamard_block if bits == 4 and self.incoherence == "hadamard" else 0
            alpha = self.channel_alpha if bits == 4 and self.incoherence == "channel" else 0.0
            replacement = quantize_linear(
                module,
                bits,
                hadamard_block=hadamard,
                channel_alpha=alpha,
            )
            set_submodule(model, name, replacement)
        return model
