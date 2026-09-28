from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from isoquant.registry import register
from isoquant.techniques.base import Technique
from isoquant.techniques.protect_gates import bits_for
from isoquant.techniques.quant_grid import (
    AWQLinear,
    capture_linear_inputs,
    set_submodule,
)
from isoquant.types import EvalContext


def _qmax(bits: int) -> int:
    return {4: 7, 8: 127}[bits]


def awq_channel_scale(x: torch.Tensor, alpha: float) -> torch.Tensor:
    """Per-input-channel AWQ scale: relative activation magnitude raised to ``alpha``.

    ``s_i = (mean_b |x_{b,i}| / max_j mean_b |x_{b,j}|)^alpha`` — larger on
    activation-salient channels. The stored weight is multiplied by ``s`` and the activation
    divided by it at inference, leaving the exact output unchanged.
    """
    mag = x.reshape(-1, x.shape[-1]).abs().mean(dim=0).float()
    mag = mag / mag.max().clamp_min(1e-8)
    return mag.pow(alpha)


def awq_group(
    weight: torch.Tensor,
    x: torch.Tensor,
    bits: int = 4,
    group_size: int = 128,
    alpha: float = 0.7,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """AWQ grid: activation-aware per-channel scale + per-group absmax codes.

    Returns ``(codes, scale, channel_scale)`` with the effective weight
    ``W ≈ (codes * scale[:, group_of]) / channel_scale`` and inference output
    ``(x / channel_scale) @ dequant.T``.
    """
    qmax = _qmax(bits)
    channel_scale = awq_channel_scale(x, alpha)
    scaled = weight.detach().float() * channel_scale.view(1, -1)
    out, in_ = scaled.shape
    ngroups = (in_ + group_size - 1) // group_size
    # Zero-pad the last (possibly partial) group: absmax is unaffected by zeros.
    pad = ngroups * group_size - in_
    s = F.pad(scaled, (0, pad)) if pad else scaled
    scale = (s.view(out, ngroups, group_size).abs().amax(dim=2) / qmax).clamp_min(1e-8)
    group_of = torch.arange(in_, device=scaled.device) // group_size
    codes = torch.clamp(torch.round(scaled / scale[:, group_of]), -qmax, qmax).to(torch.int8)
    return codes, scale, channel_scale


def awq_group_linear(
    linear: nn.Linear,
    x: torch.Tensor,
    bits: int = 4,
    group_size: int = 128,
    alpha: float = 0.7,
) -> AWQLinear:
    codes, scale, channel_scale = awq_group(linear.weight, x, bits, group_size, alpha)
    module = AWQLinear(
        linear.in_features,
        linear.out_features,
        bits,
        group_size,
        bias=linear.bias is not None,
    )
    module.load(codes, scale, channel_scale, linear.bias)
    return module


@register("technique")
class QuantizeAWQ(Technique):
    """AWQ: activation-aware weight quantization (Lin et al., MLSys'24).

    Scales each input channel by its relative activation magnitude ``s``
    (``s_i ∝ (actmag_i / max)^alpha``) and stores the scaled weight ``W * diag(s)`` on a
    per-group int grid; at inference the activation is divided by ``s``. This protects the
    activation-salient channels from "polluter" channels (large weight, negligible
    activation) that would otherwise inflate the group step — with no Hessian and far cheaper
    calibration than GPTQ. The recurrence and ``lm_head`` linears are kept at int8 (as in
    ``hybrid_q4``), and ``output_gate`` too when ``protect_output_gate`` is set. Needs a
    ``ctx.example_inputs`` calibration batch.
    """

    name = "quantize_awq"
    kind = "compressive"
    terminal = True

    def __init__(
        self,
        bits: int = 4,
        group_size: int = 128,
        alpha: float = 0.7,
        protect_output_gate: bool = False,
        protect_recurrent: bool = True,
    ) -> None:
        super().__init__(
            bits=bits, group_size=group_size, alpha=alpha, protect_output_gate=protect_output_gate,
            protect_recurrent=protect_recurrent,
        )
        if bits not in (4, 8):
            raise ValueError("bits must be 4 or 8")
        if group_size < 1:
            raise ValueError("group_size must be >= 1")
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self.bits = bits
        self.group_size = group_size
        self.alpha = alpha
        self.protect_output_gate = protect_output_gate
        self.protect_recurrent = protect_recurrent

    def apply(self, model: nn.Module, ctx: EvalContext) -> nn.Module:
        model = model.eval()
        named = [(name, module) for name, module in model.named_modules() if name and isinstance(module, nn.Linear)]
        if not named:
            raise RuntimeError("quantize_awq found no nn.Linear layers")
        example = getattr(ctx, "example_inputs", None)
        if not example:
            raise RuntimeError(
                "quantize_awq needs ctx.example_inputs (a calibration batch) for the per-channel scales"
            )
        captured = capture_linear_inputs(model, example)
        for name, module in named:
            x = captured.get(name)
            if x is None:
                raise RuntimeError(f"quantize_awq: no calibration input captured for {name}")
            bits = max(self.bits, bits_for(name, self.protect_output_gate, self.protect_recurrent))
            set_submodule(model, name, awq_group_linear(module, x, bits, self.group_size, self.alpha))
            captured.pop(name, None)  # drop this layer's calibration input
        return model
