from __future__ import annotations

import math

import torch
import torch.nn as nn

from isoquant.registry import register
from isoquant.techniques.base import Technique
from isoquant.techniques.protect_gates import bits_for
from isoquant.techniques.quant_grid import block_hadamard, fitting_hadamard_block, set_submodule, transform_budget_check
from isoquant.types import EvalContext


def _kmeans(
    data: torch.Tensor,
    k: int,
    iters: int = 25,
    seed: int = 0,
    chunk_size: int = 65536,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Plain k-means. Returns ``(codes, codebook)``: codes uint8 ``(N,)``, codebook float32 ``(k, d)``."""
    n, d = data.shape
    dev = data.device
    g = torch.Generator().manual_seed(seed)  # CPU generator: build indices on CPU, move to dev
    k = min(k, n)
    perm = torch.randperm(n, generator=g).to(dev)
    codebook = data[perm][:k].clone().float()
    codes = torch.empty(n, dtype=torch.uint8, device=dev)
    for _ in range(max(1, iters)):
        for s in range(0, n, chunk_size):
            c = data[s : s + chunk_size]
            dist = (c**2).sum(-1)[:, None] - 2.0 * (c @ codebook.t()) + (codebook**2).sum(-1)[None, :]
            codes[s : s + c.shape[0]] = dist.argmin(1).to(torch.uint8)
        counts = torch.bincount(codes.long(), minlength=k).float()
        sums = torch.zeros_like(codebook)
        sums.scatter_add_(0, codes[:, None].long().expand(-1, d), data)
        live = counts > 0
        codebook[live] = sums[live] / counts[live, None]
        dead = ~live
        if dead.any():
            idx = torch.randint(0, n, (int(dead.sum()),), generator=g).to(dev)
            codebook[dead] = data[idx]
    return codes, codebook


def aqlm_fit(
    weight: torch.Tensor,
    sub_size: int = 8,
    n_codebooks: int = 2,
    codebook_size: int = 256,
    iters: int = 25,
    seed: int = 0,
    hadamard_block: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """AQLM-style additive vector quantization (Egiazarian et al., ICML'24).

    Each row is split into sub-vectors of length ``sub_size``. Every sub-vector is represented
    as the *sum* of ``n_codebooks`` codewords drawn from ``n_codebooks`` separate codebooks of
    ``codebook_size`` entries each, fit greedily on successive residuals (codebook 0 on the data,
    codebook 1 on the residual, ...). Stored rate is ``n_codebooks`` bits/weight (each code is a
    full byte for a ``sub_size=8`` sub-vector), with no packing. The additive structure gives
    ``codebook_size ** n_codebooks`` effective points at the same rate — far richer than a single
    k-means codebook, which is what lets AQLM reach near-4-bit quality at 2 bits.
    """
    w = weight.detach().float()
    if hadamard_block:
        w = block_hadamard(w, hadamard_block)
    out, in_ = w.shape
    nsub = in_ // sub_size
    sub = w.reshape(out, nsub, sub_size).reshape(-1, sub_size)
    n = sub.shape[0]
    dev = sub.device
    codebooks = torch.empty(n_codebooks, codebook_size, sub_size, dtype=torch.float32, device=dev)
    codes = torch.empty(n, n_codebooks, dtype=torch.uint8, device=dev)
    residual = sub.clone()
    for k in range(n_codebooks):
        ck, bk = _kmeans(residual, codebook_size, iters, seed + k)
        codebooks[k] = bk
        codes[:, k] = ck
        residual = residual - bk[codes[:, k].long()]
    return codes.reshape(out, nsub, n_codebooks), codebooks


def aqlm_refine(
    codes: torch.Tensor,
    codebooks: torch.Tensor,
    weight: torch.Tensor,
    x: torch.Tensor,
    iters: int = 20,
    lr: float = 1e-3,
    hadamard_block: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """AQLM's input-adaptive joint refinement (lightweight).

    With the code assignments fixed, run a few gradient steps on the (continuous) codebook
    entries to minimize the calibration *output* error ``|| x (W - W_q)^T ||^2``. This is the step
    that makes additive VQ beat a weight-MSE-only fit: the codebooks move to reduce error in the
    directions the layer's inputs actually activate. Returns refined ``(codes, codebooks)``.
    """
    out, in_ = weight.shape
    d = codebooks.shape[-1]
    nsub = in_ // d
    x = x.reshape(-1, in_).float()
    w = weight.detach().float()
    if hadamard_block:
        x = block_hadamard(x, hadamard_block)
        w = block_hadamard(w, hadamard_block)
    codebooks = codebooks.clone().float()
    codes = codes.long()
    n = codebooks.shape[0]
    for _ in range(max(0, iters)):
        # W_q (out, in) in the rotated basis, differentiable in the codebooks.
        wq = _aqlm_dequant(codes, codebooks).reshape(out, in_)
        err_out = x @ (w - wq).t()  # (B, out)
        grad_wq = -(err_out.t() @ x)  # (out, in)
        grad_wq = grad_wq.reshape(out, nsub, d)
        g = torch.zeros_like(codebooks)  # (K, C, d)
        flat = codes.reshape(-1, n)  # (out*nsub, K)
        gq = grad_wq.reshape(-1, d)  # (out*nsub, d)
        for k in range(n):
            g[k].scatter_add_(0, flat[:, k][:, None].expand(-1, d), gq)
            cnt = torch.bincount(flat[:, k], minlength=codebooks.shape[1]).to(codebooks.dtype)
            g[k] = g[k] / (cnt.view(-1, 1) + 1e-8)  # mean gradient per codeword (stable step)
        codebooks = codebooks - lr * g
    return codes, codebooks


def _aqlm_dequant(codes: torch.Tensor, codebooks: torch.Tensor) -> torch.Tensor:
    """(out, nsub, K) codes + (K, C, d) codebooks -> (out, nsub, d) = sum_k codebook_k[codes_k]."""
    K = codebooks.shape[0]
    parts = [codebooks[k][codes[..., k].long()] for k in range(K)]  # each (out, nsub, d)
    return torch.stack(parts, dim=-2).sum(dim=-2)


class AddVQLinear(nn.Module):
    """Drop-in ``nn.Linear`` quantized with additive vector quantization (AQLM).

    Each row is split into sub-vectors of length ``sub_size``; each sub-vector is the sum of
    ``n_codebooks`` codewords from separate codebooks. Stored rate is ``n_codebooks`` bits/weight
    for ``sub_size=8`` (each code a byte), plus the small shared codebooks. Because a whole
    sub-vector is chosen jointly from the additive product of the codebooks, correlated weights are
    captured far more efficiently than scalar int or a single k-means codebook at the same rate.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        sub_size: int,
        n_codebooks: int,
        codebook_size: int,
        bias: bool,
        hadamard_block: int = 0,
    ) -> None:
        super().__init__()
        if sub_size < 1 or in_features % sub_size:
            raise ValueError("sub_size must divide in_features and be >= 1")
        if n_codebooks < 1:
            raise ValueError("n_codebooks must be >= 1")
        self.in_features = in_features
        self.out_features = out_features
        self.sub_size = sub_size
        self.n_codebooks = n_codebooks
        self.codebook_size = codebook_size
        self.nsub = in_features // sub_size
        self.hadamard_block = hadamard_block
        self.register_buffer("codebooks", torch.empty(n_codebooks, codebook_size, sub_size))
        self.register_buffer("codes", torch.empty(out_features, self.nsub, n_codebooks, dtype=torch.uint8))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    def load(self, codes: torch.Tensor, codebooks: torch.Tensor, bias: torch.Tensor | None) -> None:
        self.codes = codes.detach().to(torch.uint8)
        self.codebooks = codebooks.detach().float()
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().float(), requires_grad=False)

    def dequantized(self) -> torch.Tensor:
        return _aqlm_dequant(self.codes.long(), self.codebooks).reshape(self.out_features, self.in_features)

    def reconstructed_weight(self) -> torch.Tensor:
        weight = self.dequantized()
        if self.hadamard_block:
            weight = block_hadamard(weight, self.hadamard_block)
        return weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        weight = self.dequantized()
        if self.hadamard_block:
            x = block_hadamard(x, self.hadamard_block)
        x = x.float()
        return nn.functional.linear(x, weight, self.bias).to(dt)


def aqlm_group_linear(
    linear: nn.Linear,
    x: torch.Tensor | None,
    sub_size: int = 8,
    n_codebooks: int = 2,
    codebook_size: int = 256,
    iters: int = 25,
    seed: int = 0,
    refine_iters: int = 0,
    hadamard_block: int = 0,
) -> AddVQLinear:
    block = fitting_hadamard_block(linear.in_features, hadamard_block)
    codes, codebooks = aqlm_fit(linear.weight, sub_size, n_codebooks, codebook_size, iters, seed, block)
    if x is not None and refine_iters > 0:
        codes, codebooks = aqlm_refine(codes, codebooks, linear.weight, x, refine_iters, hadamard_block=block)
    module = AddVQLinear(
        linear.in_features,
        linear.out_features,
        sub_size,
        n_codebooks,
        codebook_size,
        bias=linear.bias is not None,
        hadamard_block=block,
    )
    module.load(codes, codebooks, linear.bias)
    return module


@register("technique")
class QuantizeAQLM(Technique):
    """AQLM: additive vector quantization for sub-4-bit weights (Egiazarian et al., ICML'24).

    Splits each row into ``sub_size``-length sub-vectors and represents each as the *sum* of
    ``n_codebooks`` codewords from separate learned codebooks (fit greedily on successive
    residuals, then optionally refined on the calibration output error). Stored rate is
    ``n_codebooks`` bits/weight for ``sub_size=8`` (each code a byte) — so ``n_codebooks=2`` is a
    true 2-bit method and ``n_codebooks=4`` a 4-bit method. The additive product of the codebooks
    gives ``codebook_size ** n_codebooks`` effective points at the same rate, which is what lets
    2-bit AQLM reach near-4-bit quality on the FFN/attention linears. Like ``quantize_vq``, the
    error-amplifying linears (recurrence and ``lm_head``; ``output_gate`` too when protected) are
    left at full precision, and ``hadamard_block`` adds QuaRot-style incoherence (block-Hadamard
    rotation of the weight rows and, at inference, the activation).
    """

    name = "quantize_aqlm"
    kind = "compressive"
    terminal = True

    def __init__(
        self,
        sub_size: int = 8,
        n_codebooks: int = 2,
        codebook_size: int = 256,
        iters: int = 25,
        refine_iters: int = 0,
        seed: int = 0,
        protect_output_gate: bool = False,
        protect_recurrent: bool = True,
        hadamard_block: int = 0,
    ) -> None:
        super().__init__(
            sub_size=sub_size,
            n_codebooks=n_codebooks,
            codebook_size=codebook_size,
            iters=iters,
            refine_iters=refine_iters,
            seed=seed,
            protect_output_gate=protect_output_gate,
            protect_recurrent=protect_recurrent,
            hadamard_block=hadamard_block,
        )
        if sub_size < 1:
            raise ValueError("sub_size must be >= 1")
        if n_codebooks < 1:
            raise ValueError("n_codebooks must be >= 1")
        if not 2 <= codebook_size <= 256:
            raise ValueError("codebook_size must be in [2, 256] (one byte per code)")
        self.sub_size = sub_size
        self.n_codebooks = n_codebooks
        self.codebook_size = codebook_size
        self.iters = iters
        self.refine_iters = refine_iters
        self.seed = seed
        self.protect_output_gate = protect_output_gate
        self.protect_recurrent = protect_recurrent
        self.hadamard_block = hadamard_block

    def apply(self, model: nn.Module, ctx: EvalContext) -> nn.Module:
        model = model.eval()
        named = [(name, module) for name, module in model.named_modules() if name and isinstance(module, nn.Linear)]
        if not named:
            raise RuntimeError("quantize_aqlm found no nn.Linear layers")
        example = getattr(ctx, "example_inputs", None)
        captured = {}
        if example is not None and self.refine_iters > 0:
            from isoquant.techniques.quant_grid import capture_linear_inputs

            captured = capture_linear_inputs(model, example)
        print(f"[quantize_aqlm] {transform_budget_check(model, ctx.transform_safety_gb)}")
        named.sort(key=lambda t: t[1].in_features * t[1].out_features)  # big layers last: shrinks model_resident at the peak
        for name, module in named:
            if bits_for(name, self.protect_output_gate, self.protect_recurrent) == 8:
                continue
            if module.in_features % self.sub_size:
                raise RuntimeError(
                    f"quantize_aqlm: {name} in_features {module.in_features} not divisible by sub_size {self.sub_size}"
                )
            x = captured.get(name)
            set_submodule(
                model,
                name,
                aqlm_group_linear(
                    module,
                    x,
                    self.sub_size,
                    self.n_codebooks,
                    self.codebook_size,
                    self.iters,
                    self.seed,
                    self.refine_iters,
                    self.hadamard_block,
                ),
            )
        return model
