from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from isoquant.registry import register
from isoquant.techniques.base import Technique
from isoquant.techniques.protect_gates import bits_for
from isoquant.techniques.quant_grid import (
    GroupIntLinear,
    block_hadamard,
    capture_linear_inputs,
    fitting_hadamard_block,
    pack_int4,
    set_submodule,
    transform_budget_check,
)
from isoquant.types import EvalContext


def _qmax(bits: int) -> int:
    return {4: 7, 8: 127}[bits]


def group_scales(weight: torch.Tensor, bits: int, group_size: int) -> torch.Tensor:
    """Per-group (out, ngroups) absmax scales: group ``g`` covers input channels
    ``[g*group_size, (g+1)*group_size)`` and its scale is ``max|W|/qmax``."""
    qmax = _qmax(bits)
    out, in_ = weight.shape
    ngroups = (in_ + group_size - 1) // group_size
    # Zero-pad the last (possibly partial) group: absmax is unaffected by zeros.
    pad = ngroups * group_size - in_
    w = F.pad(weight, (0, pad)) if pad else weight
    return (w.view(out, ngroups, group_size).abs().amax(dim=2) / qmax).clamp_min(1e-8)


def gptq_group(
    weight: torch.Tensor,
    x: torch.Tensor,
    bits: int = 4,
    group_size: int = 128,
    damp_frac: float = 0.01,
    hadamard_block: int = 0,
    block_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GPTQ-style error-compensated quantization with per-group scales.

    Minimizes the calibration output error ``|| x (W - W_q)^T ||^2``. Each input
    column's code is chosen on its group's grid, and the rounding error is pushed
    into the not-yet-quantized columns via the activation Hessian ``H = x^T x``
    (sequential OBD/GPTQ solve). The per-group grid — not a single per-row scale — is
    what leaves enough rounding error to redistribute.

    With ``hadamard_block`` the weight and the calibration activation are first
    block-Hadamard-rotated (QuaRot-style incoherence), so the grid sees spread-out
    columns; at inference the same rotation is applied to the activation.

    Returns ``(codes, scale)``: int8 codes (out, in) in ``[-qmax, qmax]`` and
    per-group scales (out, ngroups), with ``W_q = codes * scale[:, group_of]``.
    """
    qmax = _qmax(bits)
    out, in_ = weight.shape
    # Single private float32 working buffer. bf16 -> float32 is a copy (safe to mutate); an
    # already-float32 weight is aliased and mutated in place (callers pass a buffer they
    # won't keep). This avoids the old `w = weight.float()` + `w = w.clone()` double copy.
    w = weight.detach()
    if w.dtype != torch.float32:
        w = w.float()
    x = x.reshape(-1, in_).float()
    if hadamard_block:
        w = block_hadamard(w, hadamard_block)
        x = block_hadamard(x, hadamard_block)
    scales = group_scales(w, bits, group_size)
    group_of = torch.arange(in_) // group_size
    h = 2.0 * (x.t() @ x)
    damp = damp_frac * float(torch.diag(h).mean())
    hinv = torch.linalg.inv(h + damp * torch.eye(in_, dtype=h.dtype, device=h.device))
    codes = torch.empty(out, in_, dtype=torch.int8, device=weight.device)
    # Block form of the sequential GPTQ update (AutoGPTQ-style): columns are
    # quantized in blocks of ``block_size``; inside a block the per-column updates
    # touch only the block, and the block's total error is distributed to every
    # later column with ONE matmul (E @ Hinv[block, :]). The state of w at each
    # block boundary is exactly the sequential state, so the result is the
    # sequential GPTQ result — with in//block_size GEMMs instead of ``in``
    # Python-iteration rank-1 updates.
    g = max(1, min(int(block_size), in_))
    for j0 in range(0, in_, g):
        j1 = min(j0 + g, in_)
        has_tail = j1 < in_
        err_block = torch.empty(out, j1 - j0, dtype=torch.float32, device=w.device) if has_tail else None
        for j in range(j0, j1):
            col = w[:, j]
            sc = scales[:, group_of[j]]
            code = torch.clamp(torch.round(col / sc), -qmax, qmax).to(torch.int8)
            codes[:, j] = code
            err = (col - code.float() * sc) / hinv[j, j]
            if has_tail:
                err_block[:, j - j0] = err
            if j + 1 < j1:
                w[:, j + 1 : j1] -= err.view(-1, 1) * hinv[j, j + 1 : j1]
        if has_tail:
            w[:, j1:] -= err_block @ hinv[j0:j1, j1:]
    return codes, scales


def gptq_group_linear(
    linear: nn.Linear,
    x: torch.Tensor,
    bits: int = 4,
    group_size: int = 128,
    damp_frac: float = 0.01,
    hadamard_block: int = 0,
    gptq_block: int = 128,
) -> GroupIntLinear:
    """Quantize ``linear`` with per-group GPTQ into a ``GroupIntLinear`` substrate."""
    block = fitting_hadamard_block(linear.in_features, hadamard_block)
    codes, scales = gptq_group(linear.weight, x, bits, group_size, damp_frac, block, gptq_block)
    module = GroupIntLinear(
        linear.in_features,
        linear.out_features,
        bits,
        group_size,
        bias=linear.bias is not None,
        hadamard_block=block,
    )
    with torch.no_grad():
        module.scale = scales
        if bits == 4:
            module.packed_weight = pack_int4(codes)
        else:
            module.qweight = codes
        if linear.bias is not None:
            module.bias = nn.Parameter(linear.bias.detach().float(), requires_grad=False)
    return module


@register("technique")
class QuantizeGPTQ(Technique):
    """GPTQ-style per-group int4/int8 with activation-Hessian error compensation.

    The per-row absmax grid (``hybrid_q4``/``quantize_dynamic``) rounds every entry
    to the nearest point of one coarse per-row scale; a single entry defines that
    scale and is therefore exact, so there is little error left to exploit. GPTQ uses
    a finer per-group grid and, instead of rounding independently, picks each column's
    code to minimize the *calibration output* error, pushing its rounding error into
    the remaining columns via the activation Hessian ``x^T x``. Like ``hybrid_q4``,
    the recurrence and ``lm_head`` linears are kept at int8 (their rounding is amplified
    into the recurrent state / logits), and ``output_gate`` too when
    ``protect_output_gate`` is set; every other linear uses ``bits``. Setting
    ``hadamard_block`` adds QuaRot-style incoherence (block-Hadamard rotation of weight and
    calibration activation) on top of the per-group grid. Needs a ``ctx.example_inputs``
    calibration batch.
    """

    name = "quantize_gptq"
    kind = "compressive"
    terminal = True

    def __init__(
        self,
        bits: int = 4,
        group_size: int = 128,
        damp_frac: float = 0.01,
        protect_output_gate: bool = False,
        protect_recurrent: bool = True,
        hadamard_block: int = 0,
        gptq_block: int = 128,
    ) -> None:
        super().__init__(
            bits=bits,
            group_size=group_size,
            damp_frac=damp_frac,
            protect_output_gate=protect_output_gate,
            protect_recurrent=protect_recurrent,
            hadamard_block=hadamard_block,
            gptq_block=gptq_block,
        )
        if bits not in (4, 8):
            raise ValueError("bits must be 4 or 8")
        if group_size < 1:
            raise ValueError("group_size must be >= 1")
        self.bits = bits
        self.group_size = group_size
        self.damp_frac = damp_frac
        self.protect_output_gate = protect_output_gate
        self.protect_recurrent = protect_recurrent
        self.hadamard_block = hadamard_block
        self.gptq_block = gptq_block

    def apply(self, model: nn.Module, ctx: EvalContext) -> nn.Module:
        model = model.eval()
        named = [(name, module) for name, module in model.named_modules() if name and isinstance(module, nn.Linear)]
        if not named:
            raise RuntimeError("quantize_gptq found no nn.Linear layers")
        example = getattr(ctx, "example_inputs", None)
        if not example:
            raise RuntimeError("quantize_gptq needs ctx.example_inputs (a calibration batch) to build the Hessian")
        captured = capture_linear_inputs(model, example)
        print(f"[quantize_gptq] {transform_budget_check(model, ctx.transform_safety_gb)}")
        named.sort(key=lambda t: t[1].in_features * t[1].out_features)  # big layers last: shrinks model_resident at the peak
        for name, module in named:
            x = captured.get(name)
            if x is None:
                raise RuntimeError(f"quantize_gptq: no calibration input captured for {name}")
            bits = max(self.bits, bits_for(name, self.protect_output_gate, self.protect_recurrent))
            set_submodule(
                model,
                name,
                gptq_group_linear(module, x, bits, self.group_size, self.damp_frac, self.hadamard_block, self.gptq_block),
            )
            captured.pop(name, None)  # drop this layer's calibration input; only the unquantized rest is still needed
        return model
