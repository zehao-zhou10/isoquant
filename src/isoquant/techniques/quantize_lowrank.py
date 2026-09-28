from __future__ import annotations

import torch
import torch.nn as nn

from isoquant.registry import register
from isoquant.techniques.base import Technique
from isoquant.techniques.quant_grid import set_submodule
from isoquant.techniques.trunc_svd import randomized_svd
from isoquant.types import EvalContext


class LowRankLinear(nn.Module):
    """y = x @ (A @ B + dequant(residual))^T + bias.

    A @ B is the truncated SVD of the original weight. The residual is stored
    as per-row INT8 so the large singular directions are not rounded away.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight_a = nn.Parameter(torch.empty(out_features, 1), requires_grad=False)
        self.weight_b = nn.Parameter(torch.empty(1, in_features), requires_grad=False)
        self.register_buffer("residual_weight", torch.empty(out_features, in_features, dtype=torch.int8))
        self.register_buffer("scale", torch.empty(out_features, 1))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    def reconstructed_weight(self) -> torch.Tensor:
        low = self.weight_a.detach().float() @ self.weight_b.detach().float()
        residual = self.residual_weight.detach().float() * self.scale.detach().float()
        return low + residual

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = torch.matmul(x, self.weight_b.t())
        out = torch.matmul(hidden, self.weight_a.t())
        residual = self.residual_weight.float() * self.scale
        out = out + torch.matmul(x, residual.t())
        if self.bias is not None:
            out = out + self.bias
        return out


def _quantize_linear(linear: nn.Linear, rank: int) -> LowRankLinear:
    weight = linear.weight.detach().float()
    out_features, in_features = weight.shape
    rank = max(1, min(rank, in_features, out_features))
    u, s, vh = randomized_svd(weight, rank, seed=0)
    factor_a = u[:, :rank] * s[:rank]
    factor_b = vh[:rank, :]
    residual = weight - factor_a @ factor_b
    scale = residual.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
    quantized = torch.clamp(torch.round(residual / scale), -128, 127).to(torch.int8)

    module = LowRankLinear(in_features, out_features, bias=linear.bias is not None)
    with torch.no_grad():
        module.weight_a = nn.Parameter(factor_a.contiguous(), requires_grad=False)
        module.weight_b = nn.Parameter(factor_b.contiguous(), requires_grad=False)
        module.residual_weight = quantized.contiguous()
        module.scale = scale.contiguous()
        if linear.bias is not None:
            module.bias = nn.Parameter(linear.bias.detach().float().contiguous(), requires_grad=False)
    return module


@register("technique")
class QuantizeLowRank(Technique):
    """Keep a low-rank SVD factor in full precision and INT8-quantize the residual.

    This is the SVDQuant pattern in miniature: the dominant directions stay
    exact, and quantization error lands on the smaller leftover.

    Note: this is a *quality* edit, not a size win. The residual is stored as a
    full per-row INT8 matrix, so the substrate is ~plain int8 (slightly larger,
    with the low-rank factors on top). Density improves only if keeping the
    dominant directions exact lets the int8 residual quantize more cleanly.
    """

    name = "quantize_lowrank"
    kind = "compressive"
    terminal = True

    def __init__(self, rank: int = 16) -> None:
        super().__init__(rank=rank)
        self.rank = rank

    def apply(self, model: nn.Module, ctx: EvalContext) -> nn.Module:
        del ctx
        model = model.to("cpu").eval()
        replacements = [
            (name, module)
            for name, module in model.named_modules()
            if name and isinstance(module, nn.Linear)
        ]
        if not replacements:
            raise RuntimeError("quantize_lowrank found no nn.Linear layers")
        for name, module in replacements:
            set_submodule(model, name, _quantize_linear(module, self.rank))
        return model
