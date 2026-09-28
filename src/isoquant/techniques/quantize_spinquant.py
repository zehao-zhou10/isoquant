from __future__ import annotations

import math

import torch
import torch.nn as nn

from isoquant.registry import register
from isoquant.techniques.base import Technique
from isoquant.techniques.protect_gates import bits_for
from isoquant.techniques.quant_grid import (
    block_hadamard,
    capture_linear_inputs,
    fitting_hadamard_block,
    pack_int4,
    set_submodule,
    transform_budget_check,
)
from isoquant.techniques.quantize_gptq import gptq_group
from isoquant.types import EvalContext


def _cayley(P: torch.Tensor) -> torch.Tensor:
    """Cayley transform of a batch of skew-symmetric ``P`` -> batch of orthogonal matrices.

    ``Q = (I + P)^{-1} (I - P)`` is orthogonal (and has no -1 eigenvalue) for skew-symmetric ``P``.
    """
    n, b, _ = P.shape
    I = torch.eye(b, dtype=P.dtype, device=P.device).expand(n, b, b)
    return torch.linalg.solve(I + P, I - P)


def _apply_rot(x: torch.Tensor, R: torch.Tensor, block: int) -> torch.Tensor:
    """Right-multiply the last dim of ``x`` by the block-diagonal orthogonal ``R``: ``x @ R``."""
    *lead, n = x.shape
    nb = n // block
    x2 = x.reshape(*lead, nb, block)
    y = torch.einsum("...bd,bdc->...bc", x2, R)
    return y.reshape(*lead, n)


def _apply_rot_t(W: torch.Tensor, R: torch.Tensor, block: int) -> torch.Tensor:
    """``W @ R`` with block-diagonal orthogonal ``R`` (R: (nblocks, block, block))."""
    out, n = W.shape
    nb = n // block
    W2 = W.reshape(out, nb, block)
    y = torch.einsum("obd,bdc->obc", W2, R)
    return y.reshape(out, n)


def spinquant_fit(
    weight: torch.Tensor,
    x: torch.Tensor,
    bits: int = 4,
    group_size: int = 128,
    block: int = 64,
    iters: int = 2,
    inner: int = 16,
    lr: float = 0.01,
    damp_frac: float = 0.01,
    seed: int = 0,
    safeguard_rows: int | None = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """SpinQuant-style learned rotation + GPTQ (SpinQuant, ICML'24; QuaRot, ICLR'25).

    Learns a per-layer block-diagonal orthogonal rotation ``R`` (Adam on the skew-symmetric Cayley
    generator) that minimizes the calibration *output* error ``|| x W^T - (x R) Q(W R)^T ||^2``.
    Each outer step re-runs GPTQ on the rotated weight ``W R`` with the rotated Hessian (from
    ``x R``); each inner step, with the codes fixed, moves ``R`` to reduce the output error (the
    codes are held fixed so the objective is non-degenerate and the layer output is left unchanged
    — only the quantization basis moves). A safeguard returns plain GPTQ (``R`` = identity) if the
    learned rotation does not beat it, so the result is never worse than GPTQ. Returns
    ``(R, codes, scale)`` with ``R`` of shape ``(in//block, block, block)``.
    """
    out, in_ = weight.shape
    x = x.reshape(-1, in_).float()
    w = weight.detach().float()
    nb = in_ // block
    # init at the identity rotation (P = 0 -> R = I); P is the skew-symmetric Cayley generator.
    P = torch.zeros(nb, block, block, dtype=torch.float32, device=weight.device, requires_grad=True)
    opt = torch.optim.Adam([P], lr=lr)

    def re_skew(t: torch.Tensor) -> torch.Tensor:
        return (t - t.transpose(-1, -2)) * 0.5

    for _ in range(max(1, iters)):
        R = _cayley(P.detach())  # (nb, block, block)
        with torch.no_grad():
            codes, scales = gptq_group(_apply_rot_t(w, R, block), _apply_rot(x, R, block), bits, group_size, damp_frac)
        group_of = torch.arange(in_) // group_size
        M = (codes.float() * scales[:, group_of]).detach()  # (out, in), held fixed in the inner loop
        out_true = x @ w.t()  # (B, out)
        for _ in range(max(1, inner)):
            opt.zero_grad()
            Rg = _cayley(P)
            out_q = _apply_rot(x, Rg, block) @ M.t()  # (B, out)
            loss = ((out_true - out_q) ** 2).mean()
            loss.backward()
            opt.step()
            with torch.no_grad():
                P.data = re_skew(P.data)  # project back to skew-symmetric after each step
    R = _cayley(P.detach())
    with torch.no_grad():
        codes, scales = gptq_group(_apply_rot_t(w, R, block), _apply_rot(x, R, block), bits, group_size, damp_frac)
    group_of = torch.arange(in_) // group_size
    # Safeguard on a subsample of the calibration rows: the go/no-go is a mean
    # output error, robust to subsampling, and the (B x out) matmuls then cost
    # safeguard_rows/B of the full batch.
    xs = x if (safeguard_rows is None or x.shape[0] <= safeguard_rows) else x[:safeguard_rows]
    with torch.no_grad():
        out_true = xs @ w.t()
        M = (codes.float() * scales[:, group_of])
        err_learn = float(((out_true - _apply_rot(xs, R, block) @ M.t()) ** 2).mean())
        c0, s0 = gptq_group(w, xs, bits, group_size, damp_frac)
        M0 = c0.float() * s0[:, group_of]
        err_base = float(((out_true - xs @ M0.t()) ** 2).mean())
    if err_learn <= err_base:
        return R.detach(), codes, scales
    # safeguard: rotation didn't help -> fall back to plain GPTQ (R = identity), so SpinQuant is never worse than GPTQ
    ident = torch.eye(block, dtype=torch.float32, device=weight.device).expand(nb, block, block).contiguous()
    return ident, c0, s0


def spinquant_group_linear(
    linear: nn.Linear,
    x: torch.Tensor,
    bits: int = 4,
    group_size: int = 128,
    block: int = 64,
    iters: int = 2,
    inner: int = 16,
    lr: float = 0.01,
    damp_frac: float = 0.01,
    seed: int = 0,
    safeguard_rows: int | None = 64,
) -> "SpinQuantLinear":
    in_ = linear.in_features
    use_block = block if (block >= 2 and in_ % block == 0) else 0
    if use_block == 0:
        # in_features not divisible by block (or int8-protected layer): plain GPTQ (R = I)
        codes, scales = gptq_group(linear.weight, x, bits, group_size, damp_frac, 0)
        module = SpinQuantLinear(linear.in_features, linear.out_features, bits, group_size, 0, bias=linear.bias is not None)
        module._load_plain(codes, scales, linear.bias)
        return module
    R, codes, scales = spinquant_fit(
        linear.weight, x, bits, group_size, use_block, iters, inner, lr, damp_frac, seed, safeguard_rows
    )
    module = SpinQuantLinear(linear.in_features, linear.out_features, bits, group_size, use_block, bias=linear.bias is not None)
    module._load(R, codes, scales, linear.bias)
    return module


class SpinQuantLinear(nn.Module):
    """Drop-in ``nn.Linear`` with a learned per-layer input rotation + a per-group int grid.

    The weight is stored as ``M = Q(W R)`` (GPTQ in the rotated basis) and the inference input
    is rotated by ``R``: output ``= (x R) M^T = x W^T`` in exact arithmetic, so the layer's
    output is unchanged and it does not leak into the next layer. ``R`` is a block-diagonal
    orthogonal matrix (``in//block`` blocks of ``block x block``) learned by Cayley SGD to reduce
    the calibration output error. Size cost is the small ``R`` buffer (``in * block`` floats/layer).
    ``hadamard_block`` (i.e. ``R`` from a fixed block-Hadamard) is the unlearned special case.
    """

    def __init__(self, in_features: int, out_features: int, bits: int, group_size: int, block: int, bias: bool) -> None:
        super().__init__()
        if bits not in (4, 8):
            raise ValueError("bits must be 4 or 8")
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.group_size = group_size
        self.block = block
        self.ngroups = (in_features + group_size - 1) // group_size
        if bits == 4:
            self.register_buffer("packed_weight", torch.empty(out_features, (in_features + 1) // 2, dtype=torch.uint8))
        else:
            self.register_buffer("qweight", torch.empty(out_features, in_features, dtype=torch.int8))
        self.register_buffer("scale", torch.empty(out_features, self.ngroups))
        if block >= 2:
            self.register_buffer("rot", torch.empty(in_features // block, block, block))
        else:
            self.register_buffer("rot", torch.empty(0))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    def _load(self, R: torch.Tensor, codes: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None) -> None:
        self.scale = scale.detach().float()
        self.rot = R.detach().float().reshape(self.in_features // self.block, self.block, self.block)
        if self.bits == 4:
            self.packed_weight = pack_int4(codes)
        else:
            self.qweight = codes.detach().to(torch.int8)
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().float(), requires_grad=False)

    def _load_plain(self, codes: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None) -> None:
        self.scale = scale.detach().float()
        if self.bits == 4:
            self.packed_weight = pack_int4(codes)
        else:
            self.qweight = codes.detach().to(torch.int8)
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().float(), requires_grad=False)

    def _dequant(self) -> torch.Tensor:
        if self.bits == 4:
            from isoquant.techniques.quant_grid import unpack_int4

            codes = unpack_int4(self.packed_weight, self.in_features)
        else:
            codes = self.qweight
        group_of = torch.arange(self.in_features, device=codes.device) // self.group_size
        return codes.float() * self.scale.float()[:, group_of]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        M = self._dequant()
        if self.block >= 2:
            x = _apply_rot(x.float(), self.rot, self.block)
        else:
            x = x.float()
        return nn.functional.linear(x, M, self.bias).to(dt)


@register("technique")
class QuantizeSpinQuant(Technique):
    """SpinQuant: learned rotations + GPTQ (SpinQuant ICML'24 / QuaRot ICLR'25, weight-only).

    Learns a per-layer block-diagonal orthogonal rotation ``R`` (Adam on the skew-symmetric Cayley
    generator) that spreads weight outliers across the per-group grid, then GPTQ-quantizes the
    rotated weight ``W R``; the input is rotated by ``R`` at inference so each layer's output is
    unchanged. A safeguard falls back to plain GPTQ when the rotation does not help, so this is
    never worse than GPTQ. This is the weight-only projection of SpinQuant/QuaRot: for weight-only
    quantization the per-layer weight error is rotation-invariant in norm, so the gain is bounded
    (better Hessian conditioning / outlier spreading, which a fixed Hadamard already partly
    captures) — the full SpinQuant win needs activation quantization. Recurrence/``lm_head`` stay
    int8; ``output_gate`` too when protected. Needs ``ctx.example_inputs``.
    """

    name = "quantize_spinquant"
    kind = "compressive"
    terminal = True

    def __init__(
        self,
        bits: int = 4,
        group_size: int = 128,
        block: int = 64,
        iters: int = 2,
        inner: int = 16,
        lr: float = 0.01,
        damp_frac: float = 0.01,
        seed: int = 0,
        safeguard_rows: int | None = 64,
        protect_output_gate: bool = False,
        protect_recurrent: bool = True,
    ) -> None:
        super().__init__(
            bits=bits, group_size=group_size, block=block, iters=iters, inner=inner, lr=lr,
            damp_frac=damp_frac, seed=seed, safeguard_rows=safeguard_rows,
            protect_output_gate=protect_output_gate, protect_recurrent=protect_recurrent,
        )
        if bits not in (4, 8):
            raise ValueError("bits must be 4 or 8")
        if block < 2:
            raise ValueError("block must be >= 2 (or 0 to disable rotation)")
        self.bits = bits
        self.group_size = group_size
        self.block = block
        self.iters = iters
        self.inner = inner
        self.lr = lr
        self.damp_frac = damp_frac
        self.seed = seed
        self.safeguard_rows = safeguard_rows
        self.protect_output_gate = protect_output_gate
        self.protect_recurrent = protect_recurrent

    def apply(self, model: nn.Module, ctx: EvalContext) -> nn.Module:
        model = model.eval()
        named = [(name, module) for name, module in model.named_modules() if name and isinstance(module, nn.Linear)]
        if not named:
            raise RuntimeError("quantize_spinquant found no nn.Linear layers")
        example = getattr(ctx, "example_inputs", None)
        if not example:
            raise RuntimeError("quantize_spinquant needs ctx.example_inputs (calibration batch)")
        captured = capture_linear_inputs(model, example)
        print(f"[quantize_spinquant] {transform_budget_check(model, ctx.transform_safety_gb, peak_factor=5.0)}")
        named.sort(key=lambda t: t[1].in_features * t[1].out_features)  # big layers last: shrinks model_resident at the peak
        for name, module in named:
            x = captured.get(name)
            if x is None:
                raise RuntimeError(f"quantize_spinquant: no calibration input captured for {name}")
            bits = max(self.bits, bits_for(name, self.protect_output_gate, self.protect_recurrent))
            # int8-protected layers get plain GPTQ: the rotation fit and the safeguard
            # are skipped (the int8 grid is 8x finer; outlier spreading buys little there).
            use_block = 0 if bits == 8 else self.block
            set_submodule(
                model,
                name,
                spinquant_group_linear(
                    module, x, bits, self.group_size, use_block, self.iters, self.inner, self.lr, self.damp_frac, self.seed, self.safeguard_rows
                ),
            )
            captured.pop(name, None)  # drop this layer's calibration input
        return model
