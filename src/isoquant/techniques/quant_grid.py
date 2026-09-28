"""Shared int4/int8 grid used by the Qwen-specific compressive techniques.

Per-row symmetric quantization. Int4 weights are packed two-to-a-byte so the
size metric sees the real substrate, not an int8 stand-in.
"""

from __future__ import annotations

import hashlib
import math
from collections import OrderedDict
from typing import Any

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
    """Pack signed nibbles in [-7, 7] into uint8, two weights per byte along the last dim."""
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


def _capture_forward(model: nn.Module, example_inputs: dict[str, Any]) -> dict[str, torch.Tensor]:
    captured: dict[str, torch.Tensor] = {}
    linears = [(name, m) for name, m in model.named_modules() if name and isinstance(m, nn.Linear)]
    handles = []

    def make_hook(name: str):
        def hook(module, args, kwargs):
            if name in captured:
                return
            input_ = args[0] if args else None
            if input_ is None and isinstance(kwargs, dict):
                input_ = kwargs.get("input")
            if input_ is not None and torch.is_tensor(input_):
                captured[name] = input_.detach()

        return hook

    try:
        for name, module in linears:
            handles.append(module.register_forward_pre_hook(make_hook(name), with_kwargs=True))
        with torch.no_grad():
            model(**example_inputs)
    finally:
        for handle in handles:
            handle.remove()
    return captured


# LRU of captures keyed by the *content* of the model's original linear weights +
# the example batch. Every technique that needs calibration re-runs the same
# forward over the same original weights (each candidate gets a fresh build of
# the same model), so one capture serves all of them. The cache holds the
# canonical dict; callers get a shallow copy they can drop per layer.
_CAPTURE_CACHE: "OrderedDict[str, dict[str, torch.Tensor]]" = OrderedDict()
CAPTURE_CACHE_MAX = 1


def _tensor_bytes(t: torch.Tensor) -> bytes:
    """Three 32-byte windows (start/middle/end) as a cheap content fingerprint."""
    t = t.detach().reshape(-1)
    n = t.numel()
    out = t[: min(n, 32)].contiguous().view(torch.int8).cpu().numpy().tobytes()
    if n > 32:
        mid = n // 2
        out += t[mid : mid + 32].contiguous().view(torch.int8).cpu().numpy().tobytes()
        out += t[-32:].contiguous().view(torch.int8).cpu().numpy().tobytes()
    return out


def _capture_fingerprint(model: nn.Module, example_inputs: dict[str, Any]) -> str:
    h = hashlib.sha1()
    for name, m in model.named_modules():
        if not name or not isinstance(m, nn.Linear):
            continue
        w = m.weight
        h.update(f"{name}|{tuple(w.shape)}|{w.dtype}\x00".encode())
        h.update(_tensor_bytes(w))
    for key in sorted(example_inputs):
        v = example_inputs[key]
        if torch.is_tensor(v):
            h.update(f"ex:{key}|{tuple(v.shape)}|{v.dtype}\x00".encode())
            h.update(_tensor_bytes(v))
    return h.hexdigest()


def capture_linear_inputs(model: nn.Module, example_inputs: dict[str, Any], use_cache: bool = True) -> dict[str, torch.Tensor]:
    """Run one forward pass and record the input tensor each ``nn.Linear`` receives.

    Used to feed a calibration batch into activation-aware techniques (GPTQ, the
    activation-aware rank selection) without wiring hooks at the call site.

    Cached by content: identical original weights + identical example batch =>
    cache hit, no forward. Returns a shallow copy so per-layer drops by the
    caller cannot corrupt the shared entry.
    """
    if not use_cache:
        return _capture_forward(model, example_inputs)
    key = _capture_fingerprint(model, example_inputs)
    cached = _CAPTURE_CACHE.get(key)
    if cached is not None:
        _CAPTURE_CACHE.move_to_end(key)
        return dict(cached)
    out = _capture_forward(model, example_inputs)
    _CAPTURE_CACHE[key] = out
    while len(_CAPTURE_CACHE) > CAPTURE_CACHE_MAX:
        _CAPTURE_CACHE.popitem(last=False)
    return dict(out)


def clear_capture_cache() -> None:
    _CAPTURE_CACHE.clear()


def transform_budget_check(model: nn.Module, safety_gb: float = 0.5, peak_factor: float = 1.5) -> str:
    """Estimate the peak VRAM a per-layer transform needs and verify it fits *before* transforming.

    The transform is already layer-by-layer; the peak is one big layer. ``est_peak`` is the whole
    (bf16) model plus ``peak_factor`` x that layer's float32 working set — ``peak_factor`` encodes
    how many full-size working tensors the technique holds at once (GPTQ/AQLM ~1.5: one float
    working buffer; AWQ+ ~2.5: scaled copy + float; SpinQuant ~5: ``w`` + ``W R`` + the dequant
    ``M``). Returns a human-readable message; raises RuntimeError if the estimate exceeds
    ``free_VRAM - safety_gb`` (fail fast, before any layer is transformed). Skips on CPU.
    """
    if not torch.cuda.is_available():
        return "transform budget: no CUDA, skipping check"
    dev = next((p.device for p in model.parameters() if p.is_cuda), None)
    if dev is None:
        return "transform budget: model on CPU, no VRAM budget"
    free_mb = torch.cuda.mem_get_info(dev.index or 0)[1] / 1e6
    model_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6
    params = [m.in_features * m.out_features for m in model.modules() if isinstance(m, nn.Linear)]
    if not params:
        return "transform budget: no nn.Linear layers"
    max_params = max(params)
    max_float = max_params * 4 / 1e6
    est_peak = model_mb + max_float * peak_factor
    budget = free_mb - safety_gb * 1e3
    if est_peak > budget:
        raise RuntimeError(
            f"transform budget: est peak {est_peak/1e3:.2f} GB exceeds budget {budget/1e3:.2f} GB "
            f"(free {free_mb/1e3:.2f} GB - safety {safety_gb} GB); model {model_mb/1e3:.2f} GB, "
            f"largest layer {max_params/1e6:.2f}M params. Free up ~{(est_peak - budget)/1e3:.2f} GB "
            f"(stop the other model) or lower --transform-safety-gb."
        )
    return (
        f"transform budget: free {free_mb/1e3:.2f} GB, model {model_mb/1e3:.2f} GB, "
        f"largest layer {max_params/1e6:.2f}M -> est peak {est_peak/1e3:.2f} GB "
        f"vs budget {budget/1e3:.2f} GB (free - {safety_gb} GB) -> fits"
    )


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
        dt = x.dtype
        weight = self.dequantized_stored()
        if self.hadamard_block:
            x = block_hadamard(x, self.hadamard_block)
        else:
            weight = weight * self.channel_scale.float().view(1, -1)
        x = x.float()
        return F.linear(x, weight, self.bias).to(dt)


class GroupIntLinear(nn.Module):
    """Drop-in for ``nn.Linear`` with per-group (consecutive input-channel) int scales.

    Unlike ``IntLinear``'s single per-row scale, each group of ``group_size``
    consecutive input channels has its own scale. That finer grid is what makes
    GPTQ-style error compensation effective: with one coarse per-row scale the row-max
    entry is always exact and there is little rounding error left to redistribute.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bits: int,
        group_size: int,
        bias: bool,
        hadamard_block: int = 0,
    ) -> None:
        super().__init__()
        if bits not in (4, 8):
            raise ValueError("bits must be 4 or 8")
        if group_size < 1:
            raise ValueError("group_size must be >= 1")
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.group_size = group_size
        self.ngroups = (in_features + group_size - 1) // group_size
        self.hadamard_block = hadamard_block
        if bits == 4:
            self.register_buffer(
                "packed_weight",
                torch.empty(out_features, (in_features + 1) // 2, dtype=torch.uint8),
            )
        else:
            self.register_buffer("qweight", torch.empty(out_features, in_features, dtype=torch.int8))
        self.register_buffer("scale", torch.empty(out_features, self.ngroups))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    def load(
        self,
        codes: torch.Tensor,
        scale: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> None:
        """Store a GPTQ grid: ``codes`` int8 (out, in) and ``scale`` (out, ngroups)."""
        self.scale = scale.detach().float()
        if self.bits == 4:
            self.packed_weight = pack_int4(codes)
        else:
            self.qweight = codes.detach().to(torch.int8)
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().float(), requires_grad=False)

    def dequantized(self) -> torch.Tensor:
        if self.bits == 4:
            codes = unpack_int4(self.packed_weight, self.in_features).float()
        else:
            codes = self.qweight.float()
        group_of = torch.arange(self.in_features, device=codes.device) // self.group_size
        return codes * self.scale.float()[:, group_of]

    def reconstructed_weight(self) -> torch.Tensor:
        """Weight in the original basis (the stored grid is in the rotated basis)."""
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
        return F.linear(x, weight, self.bias).to(dt)


class LowRankQuantLinear(nn.Module):
    """Drop-in for ``nn.Linear`` = full-precision low-rank branch + a per-group int residual.

    ``W ≈ U @ V + Q`` where ``U`` (out, r), ``V`` (r, in) are kept at full precision and
    ``Q`` is the per-group int residual (same grid as ``GroupIntLinear``). The low-rank
    branch absorbs the activation-salient directions (the SVDQuant "outlier absorption"
    branch), so the residual has no outliers and quantizes on a fine grid.
    ``reconstructed_weight`` returns ``U @ V + Q`` so the size metric counts the low-rank
    bytes and the int residual honestly, not just the residual.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bits: int,
        group_size: int,
        rank: int,
        bias: bool,
        hadamard_block: int = 0,
    ) -> None:
        super().__init__()
        if bits not in (4, 8):
            raise ValueError("bits must be 4 or 8")
        if group_size < 1:
            raise ValueError("group_size must be >= 1")
        if rank < 0:
            raise ValueError("rank must be >= 0")
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.group_size = group_size
        self.ngroups = (in_features + group_size - 1) // group_size
        self.rank = rank
        self.hadamard_block = hadamard_block
        self.register_buffer("U", torch.empty(out_features, rank))
        self.register_buffer("V", torch.empty(rank, in_features))
        if bits == 4:
            self.register_buffer(
                "packed_weight",
                torch.empty(out_features, (in_features + 1) // 2, dtype=torch.uint8),
            )
        else:
            self.register_buffer("qweight", torch.empty(out_features, in_features, dtype=torch.int8))
        self.register_buffer("scale", torch.empty(out_features, self.ngroups))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    def load(
        self,
        U: torch.Tensor,
        V: torch.Tensor,
        codes: torch.Tensor,
        scale: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> None:
        """Store a SVDQuant split: low-rank factors ``U``/``V`` and the int residual grid."""
        self.U = U.detach().float()
        self.V = V.detach().float()
        self.scale = scale.detach().float()
        if self.bits == 4:
            self.packed_weight = pack_int4(codes)
        else:
            self.qweight = codes.detach().to(torch.int8)
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().float(), requires_grad=False)

    def low_rank(self) -> torch.Tensor:
        return self.U @ self.V

    def dequant_residual(self) -> torch.Tensor:
        if self.bits == 4:
            codes = unpack_int4(self.packed_weight, self.in_features).float()
        else:
            codes = self.qweight.float()
        group_of = torch.arange(self.in_features, device=codes.device) // self.group_size
        return codes * self.scale.float()[:, group_of]

    def reconstructed_weight(self) -> torch.Tensor:
        """Weight in the original basis (low-rank branch + residual are in the rotated basis)."""
        weight = self.low_rank() + self.dequant_residual()
        if self.hadamard_block:
            weight = block_hadamard(weight, self.hadamard_block)
        return weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        weight = self.low_rank() + self.dequant_residual()
        if self.hadamard_block:
            x = block_hadamard(x, self.hadamard_block)
        x = x.float()
        return F.linear(x, weight, self.bias).to(dt)


class AWQLinear(nn.Module):
    """Drop-in for ``nn.Linear`` with AWQ activation-aware per-channel scaling + a per-group int grid.

    The stored weight is ``W' = W * diag(s)`` on the per-group int grid; at inference the
    activation is divided by the same per-channel scale ``s`` so the (exact) output is
    unchanged. The scale ``s`` is larger on activation-salient channels, which shrinks the
    "polluter" channels (large weight, negligible activation) inside the stored grid so they
    stop inflating the group step, while the salient channels keep a fine grid.
    """

    def __init__(self, in_features: int, out_features: int, bits: int, group_size: int, bias: bool) -> None:
        super().__init__()
        if bits not in (4, 8):
            raise ValueError("bits must be 4 or 8")
        if group_size < 1:
            raise ValueError("group_size must be >= 1")
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.group_size = group_size
        self.ngroups = (in_features + group_size - 1) // group_size
        if bits == 4:
            self.register_buffer(
                "packed_weight",
                torch.empty(out_features, (in_features + 1) // 2, dtype=torch.uint8),
            )
        else:
            self.register_buffer("qweight", torch.empty(out_features, in_features, dtype=torch.int8))
        self.register_buffer("scale", torch.empty(out_features, self.ngroups))
        self.register_buffer("channel_scale", torch.ones(in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    def load(
        self,
        codes: torch.Tensor,
        scale: torch.Tensor,
        channel_scale: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> None:
        self.scale = scale.detach().float()
        self.channel_scale = channel_scale.detach().float().reshape(-1)
        if self.bits == 4:
            self.packed_weight = pack_int4(codes)
        else:
            self.qweight = codes.detach().to(torch.int8)
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().float(), requires_grad=False)

    def dequant_residual(self) -> torch.Tensor:
        if self.bits == 4:
            codes = unpack_int4(self.packed_weight, self.in_features).float()
        else:
            codes = self.qweight.float()
        group_of = torch.arange(self.in_features, device=codes.device) // self.group_size
        return codes * self.scale.float()[:, group_of]

    def reconstructed_weight(self) -> torch.Tensor:
        return self.dequant_residual() / self.channel_scale.float().view(1, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        return F.linear(x.float() / self.channel_scale.float().view(1, -1), self.dequant_residual(), self.bias).to(dt)


class VQLinear(nn.Module):
    """Drop-in for ``nn.Linear`` quantized with a learned vector codebook (GPTVQ/AQLM-style).

    Each row is split into sub-vectors of length ``sub_size``; every sub-vector is replaced
    by the nearest entry of a shared codebook of ``codebook_size`` codewords. Codes are stored
    as one byte per sub-vector, so the effective rate is ``8 / sub_size`` bits/weight (plus the
    small shared codebook). Because a whole sub-vector is chosen jointly, correlated weights are
    captured far more efficiently than scalar int at the same rate.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        sub_size: int,
        codebook_size: int,
        bias: bool,
        hadamard_block: int = 0,
    ) -> None:
        super().__init__()
        if sub_size < 1 or in_features % sub_size:
            raise ValueError("sub_size must divide in_features and be >= 1")
        if not 2 <= codebook_size <= 256:
            raise ValueError("codebook_size must be in [2, 256] (one byte per code)")
        self.in_features = in_features
        self.out_features = out_features
        self.sub_size = sub_size
        self.codebook_size = codebook_size
        self.nsub = in_features // sub_size
        self.hadamard_block = hadamard_block
        self.register_buffer("codebook", torch.empty(codebook_size, sub_size))
        self.register_buffer("codes", torch.empty(out_features, self.nsub, dtype=torch.uint8))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    def load(
        self,
        codes: torch.Tensor,
        codebook: torch.Tensor,
        bias: torch.Tensor | None,
    ) -> None:
        self.codes = codes.detach().to(torch.uint8)
        self.codebook = codebook.detach().float()
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().float(), requires_grad=False)

    def reconstructed_weight(self) -> torch.Tensor:
        """Weight in the original basis (the codebook lookup is in the rotated basis)."""
        weight = self.codebook[self.codes.long()].reshape(self.out_features, self.in_features)
        if self.hadamard_block:
            weight = block_hadamard(weight, self.hadamard_block)
        return weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        weight = self.codebook[self.codes.long()].reshape(self.out_features, self.in_features)
        if self.hadamard_block:
            x = block_hadamard(x, self.hadamard_block)
        x = x.float()
        return F.linear(x, weight, self.bias).to(dt)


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
