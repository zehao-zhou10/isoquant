"""Shared int4/int8 grid used by the Qwen-specific compressive techniques.

Per-row symmetric quantization. Int4 weights are packed two-to-a-byte so the
size metric sees the real substrate, not an int8 stand-in.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def fwht_last(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal Walsh-Hadamard on the last dimension. Applying it twice is identity."""
    n = x.shape[-1]
    if n < 2 or n & (n - 1):
        raise ValueError(f"Hadamard length must be a power of two, got {n}")
    y = x.float()
    h = 1
    while h < n:
        blocks = y.reshape(*y.shape[:-1], n // (2 * h), 2 * h)
        left = blocks[..., :h].clone()
        right = blocks[..., h:].clone()
        y = torch.cat((left + right, left - right), dim=-1).reshape(*x.shape[:-1], n)
        h *= 2
    return y / math.sqrt(n)


def block_hadamard(matrix: torch.Tensor, block: int) -> torch.Tensor:
    """Hadamard-rotate the last dimension in independent blocks of ``block``."""
    if block < 2:
        return matrix
    *lead, n = matrix.shape
    if n % block:
        raise ValueError(f"last dim {n} is not divisible by hadamard block {block}")
    rotated = fwht_last(matrix.reshape(*lead, n // block, block))
    return rotated.reshape(*lead, n)


def fitting_hadamard_block(in_features: int, requested: int) -> int:
    """Largest power of two that divides ``in_features`` and is <= ``requested``."""
    block = 1
    while block * 2 <= requested and in_features % (block * 2) == 0:
        block *= 2
    return block if block >= 2 else 0


def column_scales(weight: torch.Tensor, alpha: float) -> torch.Tensor:
    """Per-input-channel scales. ``alpha = 0`` is the identity grid."""
    if alpha == 0:
        return torch.ones(weight.shape[1], dtype=torch.float32, device=weight.device)
    column = weight.detach().float().norm(dim=0).clamp_min(1e-8)
    relative = column / column.mean().clamp_min(1e-8)
    return relative.pow(alpha)


def quantize_per_row(weight: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    qmax = {4: 7, 8: 127}[bits]
    scale = weight.detach().float().abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / qmax
    q = torch.clamp(torch.round(weight.detach().float() / scale), -qmax, qmax).to(torch.int8)
    return q, scale


def pack_int4(q: torch.Tensor) -> torch.Tensor:
    """Pack signed nibbles in [-8, 7] into uint8, two weights per byte along the last dim."""
    if q.shape[-1] % 2:
        q = F.pad(q, (0, 1))
    unsigned = (q.to(torch.int16) + 8).to(torch.uint8)
    low = unsigned[..., 0::2]
    high = unsigned[..., 1::2]
    return low | (high << 4)


def unpack_int4(packed: torch.Tensor, in_features: int) -> torch.Tensor:
    low = packed & 0x0F
    high = (packed >> 4) & 0x0F
    unsigned = torch.stack((low, high), dim=-1).reshape(packed.shape[0], -1)
    q = unsigned.to(torch.int16) - 8
    return q[:, :in_features].to(torch.int8)


def set_submodule(root: nn.Module, dotted: str, value: nn.Module) -> None:
    parts = dotted.split(".")
    parent: nn.Module | list = root
    for part in parts[:-1]:
        parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
    last = parts[-1]
    if last.isdigit():
        parent[int(last)] = value
    else:
        setattr(parent, last, value)


class IntLinear(nn.Module):
    """Drop-in for ``nn.Linear`` with a stored int grid.

    Hadamard mode rotates the activation, matching ``weight @ H`` stored quantized.
    Channel-scale mode divides input channels before the grid and multiplies them
    back after dequant. The two are not combined: each fixes a different failure
    of per-row absmax.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bits: int,
        bias: bool,
        hadamard_block: int = 0,
    ) -> None:
        super().__init__()
        if bits not in (4, 8):
            raise ValueError("bits must be 4 or 8")
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.hadamard_block = hadamard_block
        if bits == 4:
            self.register_buffer(
                "packed_weight",
                torch.empty(out_features, (in_features + 1) // 2, dtype=torch.uint8),
            )
        else:
            self.register_buffer(
                "qweight",
                torch.empty(out_features, in_features, dtype=torch.int8),
            )
        self.register_buffer("scale", torch.empty(out_features, 1))
        self.register_buffer("channel_scale", torch.ones(in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    def load(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        channel_scale: torch.Tensor | None = None,
    ) -> None:
        if channel_scale is not None and self.hadamard_block:
            raise ValueError("channel scales and Hadamard rotation are separate grids")
        scaled = weight.detach().float()
        if channel_scale is None:
            channel_scale = torch.ones(self.in_features, dtype=torch.float32)
        else:
            channel_scale = channel_scale.detach().float().reshape(-1)
            scaled = scaled / channel_scale.view(1, -1)
        if self.hadamard_block:
            scaled = block_hadamard(scaled, self.hadamard_block)
        q, scale = quantize_per_row(scaled, self.bits)
        self.scale = scale
        self.channel_scale = channel_scale
        if self.bits == 4:
            self.packed_weight = pack_int4(q)
        else:
            self.qweight = q

        if bias is not None:
            self.bias = nn.Parameter(bias.detach().float(), requires_grad=False)

    def dequantized_stored(self) -> torch.Tensor:
        if self.bits == 4:
            q = unpack_int4(self.packed_weight, self.in_features).float()
        else:
            q = self.qweight.float()
        return q * self.scale.float()

    def reconstructed_weight(self) -> torch.Tensor:
        """Weight in the original basis, after undoing rotation or channel scales."""
        weight = self.dequantized_stored()
        if self.hadamard_block:
            weight = block_hadamard(weight, self.hadamard_block)
        return weight * self.channel_scale.float().view(1, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.dequantized_stored()
        if self.hadamard_block:
            x = block_hadamard(x, self.hadamard_block)
        else:
            weight = weight * self.channel_scale.float().view(1, -1)
        return F.linear(x, weight, self.bias)


def quantize_linear(
    linear: nn.Linear,
    bits: int,
    hadamard_block: int = 0,
    channel_alpha: float = 0.0,
) -> IntLinear:
    block = hadamard_block if channel_alpha == 0 else 0
    if block:
        block = fitting_hadamard_block(linear.in_features, block)
    module = IntLinear(
        linear.in_features,
        linear.out_features,
        bits,
        bias=linear.bias is not None,
        hadamard_block=block,
    )
    scales = column_scales(linear.weight, channel_alpha) if channel_alpha else None
    module.load(linear.weight, linear.bias, channel_scale=scales)
    return module
