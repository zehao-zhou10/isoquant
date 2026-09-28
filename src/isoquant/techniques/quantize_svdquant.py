from __future__ import annotations

import torch
import torch.nn as nn

from isoquant.registry import register
from isoquant.techniques.base import Technique
from isoquant.techniques.lowrank_denoise import weighted_singular_energies
from isoquant.techniques.protect_gates import bits_for
from isoquant.techniques.quant_grid import (
    LowRankQuantLinear,
    block_hadamard,
    capture_linear_inputs,
    fitting_hadamard_block,
    set_submodule,
)
from isoquant.techniques.quantize_gptq import gptq_group
from isoquant.techniques.trunc_svd import randomized_svd
from isoquant.types import EvalContext


def svdquant_group(
    weight: torch.Tensor,
    x: torch.Tensor,
    bits: int = 4,
    group_size: int = 128,
    rank: int = 16,
    damp_frac: float = 0.01,
    hadamard_block: int = 0,
    candidates: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """SVDQuant split of a layer into a full-precision low-rank branch + an int residual.

    Keeps the top-``rank`` singular directions by activation-weighted energy
    ``s_k^2 v_k^T C_x v_k`` (the same criterion as ``lowrank_denoise``'s activation-aware
    rank) in ``U @ V``, and GPTQ-quantizes the residual ``W - U @ V``. The low-rank branch
    absorbs the directions that dominate output error — including the outliers that would
    otherwise inflate a per-group scale and blunt the whole grid — so the residual has no
    outliers and quantizes on a fine grid.

    The rank decision is made on a *candidate set*: the top-``candidates`` directions by
    plain energy ``s_k^2`` (a seeded truncated SVD, not a full one), then re-ranked by the
    activation-weighted energy computed only on those candidates — ``v_k^T C_x v_k`` costs
    ``candidates * in^2`` instead of a full ``in^3``. A direction that is far outside the
    candidate set by plain energy cannot reach the top-``rank`` by weighted energy (its
    weight factor is bounded), so the selection is the top-``rank`` of the candidate set.

    With ``hadamard_block`` the weight and calibration activation are block-Hadamard-rotated
    first (QuaRot-style incoherence), so the SVD and the residual grid operate on spread-out
    columns; at inference the same rotation is applied to the activation.

    Returns ``(U, V, codes, scale)`` with ``W ≈ U @ V + codes * scale[:, group_of]``.
    ``rank = 0`` degenerates to plain per-group GPTQ of ``W``.
    """
    rank = max(0, int(rank))
    w = weight.detach().float()
    x = x.reshape(-1, w.shape[1]).float()
    if hadamard_block:
        w = block_hadamard(w, hadamard_block)
        x = block_hadamard(x, hadamard_block)
    if rank > 0:
        u, s, vh = randomized_svd(w, max(int(candidates), rank), seed=0)
        rank = min(rank, int(s.numel()))
        c_x = (x.t() @ x) / max(int(x.shape[0]), 1)
        energies = weighted_singular_energies(s, vh, c_x)
        kept = torch.argsort(energies, descending=True)[:rank].tolist()
        U = u[:, kept] * s[kept]
        V = vh[kept, :]
        residual = w - (U @ V)
    else:
        U = w.new_zeros((w.shape[0], 0))
        V = w.new_zeros((0, w.shape[1]))
        residual = w
    codes, scales = gptq_group(residual, x, bits, group_size, damp_frac)
    return U, V, codes, scales


def svdquant_group_linear(
    linear: nn.Linear,
    x: torch.Tensor,
    bits: int = 4,
    group_size: int = 128,
    rank: int = 16,
    damp_frac: float = 0.01,
    hadamard_block: int = 0,
    candidates: int = 32,
) -> LowRankQuantLinear:
    """Quantize ``linear`` as a low-rank branch + per-group GPTQ residual."""
    block = fitting_hadamard_block(linear.in_features, hadamard_block)
    U, V, codes, scales = svdquant_group(linear.weight, x, bits, group_size, rank, damp_frac, block, candidates)
    module = LowRankQuantLinear(
        linear.in_features,
        linear.out_features,
        bits,
        group_size,
        rank=U.shape[1],
        bias=linear.bias is not None,
        hadamard_block=block,
    )
    module.load(U, V, codes, scales, linear.bias)
    return module


@register("technique")
class QuantizeSVDQuant(Technique):
    """SVDQuant-style low-rank residual quantization (weight-only W4A16).

    Split each ``nn.Linear`` into a full-precision low-rank branch (the ``rank`` most
    activation-salient singular directions, ranked by ``s_k^2 v_k^T C_x v_k``) plus a
    per-group int4/int8 GPTQ-quantized residual. This is the SVDQuant "absorb the hard
    directions in a low-rank branch, quantize the rest" paradigm (Li et al., ICLR'25)
    composed with the activation-aware rank selection from ``lowrank_denoise`` and the
    per-group GPTQ grid from ``quantize_gptq``. It trades a little substrate (the low-rank
    branch) for a much finer residual grid and lower output error. The recurrence and
    ``lm_head`` linears are kept at int8 (as in ``hybrid_q4``), and ``output_gate`` too when
    ``protect_output_gate`` is set. ``hadamard_block`` adds QuaRot-style incoherence to the
    SVD and residual grid. Needs a ``ctx.example_inputs`` calibration batch (for the rank
    criterion and the GPTQ Hessian).
    """

    name = "svdquant"
    kind = "compressive"
    terminal = True

    def __init__(
        self,
        bits: int = 4,
        group_size: int = 128,
        rank: int = 16,
        damp_frac: float = 0.01,
        protect_output_gate: bool = False,
        protect_recurrent: bool = True,
        hadamard_block: int = 0,
        candidates: int = 32,
    ) -> None:
        super().__init__(
            bits=bits,
            group_size=group_size,
            rank=rank,
            damp_frac=damp_frac,
            protect_output_gate=protect_output_gate,
            protect_recurrent=protect_recurrent,
            hadamard_block=hadamard_block,
            candidates=candidates,
        )
        if bits not in (4, 8):
            raise ValueError("bits must be 4 or 8")
        if group_size < 1:
            raise ValueError("group_size must be >= 1")
        if rank < 1:
            raise ValueError("rank must be >= 1")
        self.bits = bits
        self.group_size = group_size
        self.rank = rank
        self.damp_frac = damp_frac
        self.protect_output_gate = protect_output_gate
        self.protect_recurrent = protect_recurrent
        self.hadamard_block = hadamard_block
        self.candidates = candidates

    def apply(self, model: nn.Module, ctx: EvalContext) -> nn.Module:
        model = model.eval()
        named = [(name, module) for name, module in model.named_modules() if name and isinstance(module, nn.Linear)]
        if not named:
            raise RuntimeError("svdquant found no nn.Linear layers")
        example = getattr(ctx, "example_inputs", None)
        if not example:
            raise RuntimeError(
                "svdquant needs ctx.example_inputs (a calibration batch) for the rank criterion "
                "and the GPTQ Hessian"
            )
        captured = capture_linear_inputs(model, example)
        for name, module in named:
            x = captured.get(name)
            if x is None:
                raise RuntimeError(f"svdquant: no calibration input captured for {name}")
            bits = max(self.bits, bits_for(name, self.protect_output_gate, self.protect_recurrent))
            set_submodule(
                model,
                name,
                svdquant_group_linear(
                    module, x, bits, self.group_size, self.rank, self.damp_frac, self.hadamard_block, self.candidates
                ),
            )
            captured.pop(name, None)  # drop this layer's calibration input
        return model
