from __future__ import annotations

import torch
import torch.nn as nn

from isoquant.metrics.size import measure_size
from isoquant.techniques.quant_grid import VQLinear
from isoquant.techniques.quantize_vq import (
    QuantizeVQ,
    vq_codebook,
    vq_group_linear,
)
from isoquant.types import EvalContext


def _structured(seed: int, out: int = 16, inn: int = 64, m: int = 4):
    """Correlated sub-vectors (shared low-dim structure per sub-vector) — the regime VQ excels at."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    nsub = inn // m
    u = torch.randn(out, nsub, m, generator=g)
    w = u + 0.3 * torch.randn(out, nsub, m, generator=g)
    w = w.reshape(out, inn)
    x = torch.randn(256, inn, generator=g)
    return w, x


def _realistic(seed: int, out: int = 32, inn: int = 128, m: int = 4):
    """Mild within-sub-vector correlation + a couple of outlier channels."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    nsub = inn // m
    base = torch.randn(out, inn, generator=g)
    u = (torch.randn(out, nsub, m, generator=g) * 0.5).reshape(out, inn)
    w = base + u
    w[:, 5] = 6.0 * w[:, 5]
    w[:, 99] = 6.0 * w[:, 99]
    x = torch.randn(512, inn, generator=g)
    x[:, 5] = 3.0 * x[:, 5]
    return w, x


def _vq_err(w: torch.Tensor, x: torch.Tensor, m: int, k: int, iters: int = 60) -> float:
    codes, codebook = vq_codebook(w, sub_size=m, codebook_size=k, iters=iters)
    wq = codebook[codes.long()].reshape(w.shape)
    return float(((x @ w.t() - x @ wq.t()) ** 2).sum())


def _scalar_err(w: torch.Tensor, x: torch.Tensor, bits: int) -> float:
    qmax = {2: 1, 3: 3, 4: 7}[bits]
    scale = (w.abs().amax(dim=1, keepdim=True) / qmax).clamp_min(1e-8)
    q = torch.clamp(torch.round(w / scale), -qmax, qmax)
    return float(((x @ w.t() - x @ (q * scale).t()) ** 2).sum())


def test_vq_beats_int3_sub4bit():
    """2-bit/weight codebook VQ beats 3-bit scalar in most realistic cases (the sub-4-bit win)."""
    wins = 0
    n = 8
    for seed in range(n):
        w, x = _realistic(seed)
        if _vq_err(w, x, 4, 256) < _scalar_err(w, x, 3):
            wins += 1
    assert wins >= int(0.875 * n)


def test_vq_beats_int4_on_structured():
    w, x = _structured(0)
    assert _vq_err(w, x, 4, 256) < _scalar_err(w, x, 4)


def test_vq_codebook_shape_and_dtype():
    g = torch.Generator().manual_seed(0)
    w = torch.randn(16, 32, generator=g)
    codes, codebook = vq_codebook(w, sub_size=4, codebook_size=64, iters=30)
    assert codes.dtype == torch.uint8
    assert tuple(codes.shape) == (16, 32 // 4)
    assert tuple(codebook.shape) == (64, 4)
    assert int(codes.max()) < 64


def test_vqlinear_forward_and_lookup():
    w, x = _structured(0, out=16, inn=64)
    lin = nn.Linear(w.shape[1], w.shape[0], bias=False)
    with torch.no_grad():
        lin.weight.copy_(w)
    mod = vq_group_linear(lin, 4, 256, iters=40)
    assert isinstance(mod, VQLinear)
    wq = mod.reconstructed_weight()
    assert tuple(wq.shape) == (w.shape[0], w.shape[1])
    # Reconstructed weight is exactly the codebook lookup reshaped.
    assert torch.equal(wq, mod.codebook[mod.codes.long()].reshape(w.shape))
    # Forward matches the reconstructed weight.
    assert torch.allclose(mod(x), x @ wq.t())


def test_vqlinear_size_is_honest_sub4bit():
    in_features, out_features, m, k = 512, 256, 4, 256
    mod = vq_group_linear(nn.Linear(in_features, out_features, bias=False), m, k, iters=40)
    sz = measure_size(mod)
    assert sz["num_params"] == in_features * out_features
    assert sz["quantized_weight_bytes"] is not None
    assert sz["actual_weight_bytes"] < sz["dense_fp32_bytes"]
    # Effective rate well under 4 bits/weight (2 bits/weight codes + small codebook).
    bits_per_weight = 8.0 * sz["actual_weight_bytes"] / (in_features * out_features)
    assert bits_per_weight < 4.0


def test_quantize_vq_technique_wiring():
    w, x = _structured(1, out=16, inn=64)

    class Small(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(w.shape[1], w.shape[0])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x)

    model = Small()
    with torch.no_grad():
        model.fc.weight.copy_(w)
    ctx = EvalContext(device="cpu", seed=0)  # VQ is weight-only: no calibration batch needed
    out = QuantizeVQ(sub_size=4, codebook_size=256, iters=30).apply(model, ctx)
    assert isinstance(out.fc, VQLinear)
    assert tuple(out.fc.reconstructed_weight().shape) == (w.shape[0], w.shape[1])
    assert tuple(out(x).shape) == (x.shape[0], w.shape[0])


def test_vq_divisibility_raises():
    model = nn.Sequential(nn.Linear(10, 4))  # 10 not divisible by sub_size 4
    try:
        QuantizeVQ(sub_size=4, codebook_size=16, iters=5).apply(model, EvalContext(device="cpu", seed=0))
    except RuntimeError as exc:
        assert "divisible" in str(exc)
    else:
        raise AssertionError("expected quantize_vq to raise on non-divisible in_features")


def test_quantize_vq_invalid_params():
    for kwargs in ({"sub_size": 0}, {"codebook_size": 1}, {"codebook_size": 300}):
        try:
            QuantizeVQ(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {kwargs}")
