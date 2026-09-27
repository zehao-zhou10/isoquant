from __future__ import annotations

import torch.nn as nn

from isoquant.qwen38 import classify_tensor
from isoquant.registry import register
from isoquant.techniques.base import Technique
from isoquant.techniques.quant_grid import quantize_linear, set_submodule
from isoquant.types import EvalContext

# Roles whose linear maps write the recurrent accumulator or the logits.
# Conv, A_log, dt_bias, and norms are not nn.Linear, so they stay full precision.
_INT8_ROLES = {"recurrence", "lm_head"}


def bits_for(name: str, protect_output_gate: bool, protect_recurrent: bool = True) -> int:
    """Bits for a named linear. With ``protect_recurrent`` off, the recurrence/lm_head
    linears drop to the same grid as everything else (true 4-bit), per the finding that
    the recurrent half of a Gated-DeltaNet hybrid quantizes cleanly at 4-bit."""
    role = classify_tensor(name)
    if protect_recurrent and role in _INT8_ROLES:
        return 8
    if protect_output_gate and role == "output_gate":
        return 8
    return 4


@register("technique")
class ProtectGates(Technique):
    """Int8 on the small recurrence projections, int4 on every other linear.

    Q4_K_M already stores ``conv1d`` in float32. The decay and write projections
    (``in_proj_a``, ``in_proj_b``) are ordinary linears, so a K-quant rounds them
    with the same grid as the SwiGLU matrices. Those two maps set α and β in the
    delta update, and that error is multiplied into the state on every token.

    The output gate (``in_proj_z``) is a full ``hidden → value_dim`` matrix.
    Protecting it doubles a large slice of the file, so it stays on the int4
    grid unless ``protect_output_gate`` is set.
    """

    name = "protect_gates"
    kind = "compressive"
    terminal = True

    def __init__(self, protect_output_gate: bool = False, protect_recurrent: bool = True) -> None:
        super().__init__(protect_output_gate=protect_output_gate, protect_recurrent=protect_recurrent)
        self.protect_output_gate = protect_output_gate
        self.protect_recurrent = protect_recurrent

    def apply(self, model: nn.Module, ctx: EvalContext) -> nn.Module:
        del ctx
        model = model.eval()
        named = [
            (name, module)
            for name, module in model.named_modules()
            if name and isinstance(module, nn.Linear)
        ]
        if not named:
            raise RuntimeError("protect_gates found no nn.Linear layers")
        for name, module in named:
            bits = bits_for(name, self.protect_output_gate, self.protect_recurrent)
            set_submodule(model, name, quantize_linear(module, bits))
        return model
