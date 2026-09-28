from __future__ import annotations

import torch
import torch.nn as nn

from isoquant.registry import register
from isoquant.techniques.base import Technique
from isoquant.techniques.protect_gates import bits_for
from isoquant.techniques.quant_grid import (
    AWQLinear,
    capture_linear_inputs,
    set_submodule,
    transform_budget_check,
)
from isoquant.techniques.quantize_awq import awq_channel_scale
from isoquant.techniques.quantize_gptq import gptq_group
from isoquant.types import EvalContext


def awq_gptq_group(
    weight: torch.Tensor,
    x: torch.Tensor,
    bits: int = 4,
    group_size: int = 128,
    alpha: float = 0.7,
    damp_frac: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """AWQ activation-aware scaling *plus* GPTQ Hessian error compensation.

    Plain AWQ (``quantize_awq.awq_group``) picks the activation-salient per-channel scale and
    then *rounds to the nearest* grid point independently per group — it has no error
    compensation, so on a tiny calibration set / delta-net architecture it lands far behind
    GPTQ despite the literature saying AWQ >= GPTQ. This keeps AWQ's salient-channel scale
    ``s`` (which protects salient channels from polluters) but replaces the naive rounding with
    GPTQ's sequential Hessian solve on the AWQ-basis weight ``W * s`` using the AWQ-basis input
    ``x / s`` (whose Hessian `` (x/s)^T (x/s) `` is what the grid actually sees at inference).
    The result is strictly >= plain AWQ (keeps the scaling) and >= GPTQ (adds the scaling).
    Returns ``(codes, scale, channel_scale)`` for the ``AWQLinear`` substrate.
    """
    x2d = x.reshape(-1, x.shape[-1]).float()
    channel_scale = awq_channel_scale(x2d, alpha)
    wp = weight.detach().float() * channel_scale.view(1, -1)  # AWQ-basis weight (what the grid stores)
    xp = x2d / channel_scale.view(1, -1)                      # AWQ-basis input (H = xp^T xp)
    codes, scale = gptq_group(wp, xp, bits, group_size, damp_frac, hadamard_block=0)
    return codes, scale, channel_scale


def awq2_group_linear(
    linear: nn.Linear,
    x: torch.Tensor,
    bits: int = 4,
    group_size: int = 128,
    alpha: float = 0.7,
    damp_frac: float = 0.01,
) -> AWQLinear:
    codes, scale, channel_scale = awq_gptq_group(linear.weight, x, bits, group_size, alpha, damp_frac)
    module = AWQLinear(
        linear.in_features, linear.out_features, bits, group_size, bias=linear.bias is not None
    )
    module.load(codes, scale, channel_scale, linear.bias)
    return module


@register("technique")
class QuantizeAWQPlus(Technique):
    """AWQ + GPTQ error compensation (the fix for the sub-4-bit AWQ anomaly).

    Same activation-aware per-channel scaling as ``quantize_awq``, but the per-group codes are
    chosen by GPTQ's calibration-output-error solve instead of naive round-to-nearest. This is
    the "AWQ is supposed to be >= GPTQ" recipe made real: keep the salient-channel protection,
    add the Hessian compensation that plain AWQ omits. Recurrence and ``lm_head`` stay at int8
    (``protect_recurrent``), ``output_gate`` too when ``protect_output_gate``. Needs a
    ``ctx.example_inputs`` calibration batch.
    """

    name = "quantize_awq2"
    kind = "compressive"
    terminal = True

    def __init__(
        self,
        bits: int = 4,
        group_size: int = 128,
        alpha: float = 0.7,
        damp_frac: float = 0.01,
        protect_output_gate: bool = False,
        protect_recurrent: bool = True,
    ) -> None:
        super().__init__(
            bits=bits, group_size=group_size, alpha=alpha, damp_frac=damp_frac,
            protect_output_gate=protect_output_gate, protect_recurrent=protect_recurrent,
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
        self.damp_frac = damp_frac
        self.protect_output_gate = protect_output_gate
        self.protect_recurrent = protect_recurrent

    def apply(self, model: nn.Module, ctx: EvalContext) -> nn.Module:
        model = model.eval()
        named = [(name, module) for name, module in model.named_modules() if name and isinstance(module, nn.Linear)]
        if not named:
            raise RuntimeError("quantize_awq2 found no nn.Linear layers")
        example = getattr(ctx, "example_inputs", None)
        if not example:
            raise RuntimeError("quantize_awq2 needs ctx.example_inputs (calibration batch)")
        captured = capture_linear_inputs(model, example)
        print(f"[quantize_awq2] {transform_budget_check(model, ctx.transform_safety_gb, peak_factor=2.5)}")
        named.sort(key=lambda t: t[1].in_features * t[1].out_features)  # big layers last: shrinks model_resident at the peak
        for name, module in named:
            x = captured.get(name)
            if x is None:
                raise RuntimeError(f"quantize_awq2: no calibration input captured for {name}")
            bits = max(self.bits, bits_for(name, self.protect_output_gate, self.protect_recurrent))
            set_submodule(model, name, awq2_group_linear(module, x, bits, self.group_size, self.alpha, self.damp_frac))
            captured.pop(name, None)  # drop this layer's calibration input
        return model
