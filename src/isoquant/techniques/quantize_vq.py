from __future__ import annotations

import torch
import torch.nn as nn

from isoquant.registry import register
from isoquant.techniques.base import Technique
from isoquant.techniques.protect_gates import bits_for
from isoquant.techniques.quant_grid import (
    VQLinear,
    block_hadamard,
    fitting_hadamard_block,
    set_submodule,
)
from isoquant.types import EvalContext


def vq_codebook(
    weight: torch.Tensor,
    sub_size: int = 4,
    codebook_size: int = 256,
    iters: int = 40,
    seed: int = 0,
    hadamard_block: int = 0,
    chunk_size: int = 65536,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Learn a shared vector codebook (k-means) over the weight sub-vectors and quantize to it.

    With ``hadamard_block`` the weight rows are block-Hadamard-rotated first (QuaRot-style
    incoherence), so the sub-vectors fed to k-means are spread out; at inference the same
    rotation is applied to the activation.

    The distance matrix is computed in row-chunks of ``chunk_size``, so peak memory scales with
    ``chunk_size * codebook_size`` instead of the full ``N * codebook_size`` — identical k-means
    math, which lets the largest layers fit in a small free-VRAM window.

    Returns ``(codes, codebook)``: ``codes`` uint8 of shape ``(out, in // sub_size)`` and
    ``codebook`` of shape ``(codebook_size, sub_size)``, with
    ``W ≈ codebook[codes].reshape(out, in)``.
    """
    if sub_size < 1 or weight.shape[1] % sub_size:
        raise ValueError("sub_size must divide in_features and be >= 1")
    if not 2 <= codebook_size <= 256:
        raise ValueError("codebook_size must be in [2, 256] (one byte per code)")
    w = weight.detach().float()
    if hadamard_block:
        w = block_hadamard(w, hadamard_block)
    out, in_ = w.shape
    nsub = in_ // sub_size
    sub = w.reshape(out, nsub, sub_size).reshape(-1, sub_size)
    n = sub.shape[0]
    dev = sub.device
    generator = torch.Generator().manual_seed(seed)
    n_init = min(codebook_size, n)
    codebook = sub[torch.randperm(n, generator=generator)][:n_init].clone()
    for _ in range(max(1, iters)):
        counts = torch.zeros(codebook.shape[0], dtype=torch.long, device=dev)
        sums = torch.zeros_like(codebook)
        for s in range(0, n, chunk_size):
            c = sub[s : s + chunk_size]
            dist = (c**2).sum(-1)[:, None] - 2.0 * (c @ codebook.t()) + (codebook**2).sum(-1)[None, :]
            a = dist.argmin(1)
            counts += torch.bincount(a, minlength=codebook.shape[0])
            sums.scatter_add_(0, a[:, None].expand(-1, sub_size), c)
        active = counts > 0
        codebook[active] = sums[active] / counts[active, None]
    codes = torch.empty(n, dtype=torch.uint8, device=dev)
    for s in range(0, n, chunk_size):
        c = sub[s : s + chunk_size]
        dist = (c**2).sum(-1)[:, None] - 2.0 * (c @ codebook.t()) + (codebook**2).sum(-1)[None, :]
        codes[s : s + c.shape[0]] = dist.argmin(1).to(torch.uint8)
    return codes.reshape(out, nsub), codebook


def vq_group_linear(
    linear: nn.Linear,
    sub_size: int = 4,
    codebook_size: int = 256,
    iters: int = 40,
    seed: int = 0,
    hadamard_block: int = 0,
) -> VQLinear:
    block = fitting_hadamard_block(linear.in_features, hadamard_block)
    codes, codebook = vq_codebook(linear.weight, sub_size, codebook_size, iters, seed, block)
    module = VQLinear(
        linear.in_features,
        linear.out_features,
        sub_size,
        codebook_size,
        bias=linear.bias is not None,
        hadamard_block=block,
    )
    module.load(codes, codebook, linear.bias)
    return module


@register("technique")
class QuantizeVQ(Technique):
    """Codebook vector quantization (GPTVQ/AQLM-style) for sub-4-bit weights.

    Splits each row into sub-vectors of length ``sub_size`` and quantizes each to the nearest
    entry of a shared learned (k-means) codebook of ``codebook_size`` codewords. Codes are one
    byte per sub-vector, so the effective rate is ``8 / sub_size`` bits/weight (plus the small
    shared codebook) — enabling 2-bit and 1-bit weights. Because a whole sub-vector is chosen
    jointly, correlated weights are captured far more efficiently than scalar int at the same
    rate. Pure weight quantization: no calibration batch needed. The error-amplifying linears
    (recurrence and ``lm_head``; ``output_gate`` too when ``protect_output_gate`` is set) are
    left at full precision rather than codebook-quantized, matching ``hybrid_q4``/``protect_gates``.
    ``hadamard_block`` adds QuaRot-style incoherence (block-Hadamard rotation of the weight
    rows and, at inference, the activation) on top of the codebook.
    """

    name = "quantize_vq"
    kind = "compressive"
    terminal = True

    def __init__(
        self,
        sub_size: int = 4,
        codebook_size: int = 256,
        iters: int = 40,
        seed: int = 0,
        protect_output_gate: bool = False,
        protect_recurrent: bool = True,
        hadamard_block: int = 0,
    ) -> None:
        super().__init__(
            sub_size=sub_size,
            codebook_size=codebook_size,
            iters=iters,
            seed=seed,
            protect_output_gate=protect_output_gate,
            protect_recurrent=protect_recurrent,
            hadamard_block=hadamard_block,
        )
        if sub_size < 1:
            raise ValueError("sub_size must be >= 1")
        if not 2 <= codebook_size <= 256:
            raise ValueError("codebook_size must be in [2, 256] (one byte per code)")
        self.sub_size = sub_size
        self.codebook_size = codebook_size
        self.iters = iters
        self.seed = seed
        self.protect_output_gate = protect_output_gate
        self.protect_recurrent = protect_recurrent
        self.hadamard_block = hadamard_block

    def apply(self, model: nn.Module, ctx: EvalContext) -> nn.Module:
        model = model.eval()
        named = [(name, module) for name, module in model.named_modules() if name and isinstance(module, nn.Linear)]
        if not named:
            raise RuntimeError("quantize_vq found no nn.Linear layers")
        for name, module in named:
            # The error-amplifying linears (recurrence, lm_head, and output_gate when
            # protected) keep full precision instead of a coarse codebook, matching the
            # int8 protection hybrid_q4/protect_gates give them.
            if bits_for(name, self.protect_output_gate, self.protect_recurrent) == 8:
                continue
            if module.in_features % self.sub_size:
                raise RuntimeError(
                    f"quantize_vq: {name} in_features {module.in_features} not divisible by sub_size {self.sub_size}"
                )
            set_submodule(
                model,
                name,
                vq_group_linear(
                    module, self.sub_size, self.codebook_size, self.iters, self.seed, self.hadamard_block
                ),
            )
        return model
