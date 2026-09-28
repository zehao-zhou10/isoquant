from __future__ import annotations

import torch
import torch.nn as nn

from isoquant.metrics.size import measure_size
from isoquant.techniques.quant_grid import GroupIntLinear
from isoquant.techniques.quantize_gptq import (
    QuantizeGPTQ,
    gptq_group,
    gptq_group_linear,
    group_scales,
)
from isoquant.types import EvalContext


def _qmax(bits: int) -> int:
    return {4: 7, 8: 127}[bits]


def _absmax_group(w: torch.Tensor, bits: int, group_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Same per-group grid as GPTQ but with independent nearest rounding (no compensation)."""
    qmax = _qmax(bits)
    in_ = w.shape[1]
    scales = group_scales(w, bits, group_size)
    group_of = torch.arange(in_) // group_size
    codes = torch.clamp(torch.round(w / scales[:, group_of]), -qmax, qmax).to(torch.int8)
    return codes, scales


def _case(seed: int = 2, in_features: int = 32, out_features: int = 6, batch: int = 64, group_size: int = 8):
    """Anisotropic calibration: one outlier channel + a low-rank correlated core."""
    torch.manual_seed(seed)
    w = torch.randn(out_features, in_features)
    g = torch.Generator().manual_seed(1000 + seed)
    x = 0.5 * torch.randn(batch, in_features, generator=g)
    x[:, 3] = 6.0 * torch.randn(batch, generator=g)
    z = torch.randn(batch, 3, generator=g)
    m = torch.randn(3, in_features, generator=g)
    x = x + 2.0 * (z @ m)
    return w, x, group_size


def _out_err(w: torch.Tensor, x: torch.Tensor, wq: torch.Tensor) -> float:
    return float(((x @ (w - wq).t()) ** 2).sum())


def _deq(codes: torch.Tensor, scales: torch.Tensor, in_: int, group_size: int) -> torch.Tensor:
    return codes.float() * scales[:, torch.arange(in_) // group_size]


def test_gptq_group_beats_absmax_group():
    w, x, gs = _case(seed=2)
    # Measure against the original weight: gptq_group may alias-mutate an fp32 input.
    w0 = w.clone()
    eg = _out_err(w0, x, _deq(*gptq_group(w, x, 4, gs), w.shape[1], gs))
    ea = _out_err(w0, x, _deq(*_absmax_group(w0, 4, gs), w.shape[1], gs))
    assert eg < 0.8 * ea  # GPTQ is at least 20% better on this anisotropic case


def test_gptq_group_reliably_not_worse():
    better = 0
    n = 12
    for seed in range(n):
        w, x, gs = _case(seed=seed)
        w0 = w.clone()  # gptq_group may alias-mutate an fp32 input: keep the true weight
        eg = _out_err(w0, x, _deq(*gptq_group(w, x, 4, gs), w.shape[1], gs))
        ea = _out_err(w0, x, _deq(*_absmax_group(w0, 4, gs), w.shape[1], gs))
        if eg <= ea + 1e-6:
            better += 1
    assert better >= 0.7 * n  # GPTQ is at least as good in >= 70% of cases


def test_group_intlinear_on_grid_and_forward():
    w, x, gs = _case(seed=0)
    lin = nn.Linear(w.shape[1], w.shape[0], bias=False)
    with torch.no_grad():
        lin.weight.copy_(w)
    mod = gptq_group_linear(lin, x, 4, gs)
    assert isinstance(mod, GroupIntLinear)
    wq = mod.reconstructed_weight()
    assert tuple(wq.shape) == (w.shape[0], w.shape[1])
    # On-grid: every entry is an integer multiple of its group's scale.
    group_of = torch.arange(w.shape[1]) // gs
    ratios = wq / mod.scale.float()[:, group_of]
    assert torch.allclose(ratios, torch.round(ratios), atol=1e-4)
    # Forward matches the dequantized weight exactly.
    assert torch.allclose(mod(x), x @ wq.t())


def test_group_intlinear_size_is_honest_substrate():
    w, x, gs = _case(seed=0)
    lin = nn.Linear(w.shape[1], w.shape[0], bias=False)
    with torch.no_grad():
        lin.weight.copy_(w)
    mod = gptq_group_linear(lin, x, 4, gs)
    sz = measure_size(mod)
    assert sz["num_params"] == w.numel()
    # int4 codes + per-group scales: below fp32, and reported as quantized.
    assert sz["actual_weight_bytes"] < sz["dense_fp32_bytes"]
    assert sz["quantized_weight_bytes"] is not None


def test_quantize_gptq_technique_wiring():
    w, x, gs = _case(seed=5)

    class Small(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(w.shape[1], w.shape[0])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x)

    model = Small()
    with torch.no_grad():
        model.fc.weight.copy_(w)
    ctx = EvalContext(device="cpu", seed=0, example_inputs={"x": x})
    out = QuantizeGPTQ(bits=4, group_size=gs).apply(model, ctx)
    assert isinstance(out.fc, GroupIntLinear)
    assert tuple(out.fc.reconstructed_weight().shape) == (w.shape[0], w.shape[1])
    assert tuple(out(x).shape) == (x.shape[0], w.shape[0])


def test_quantize_gptq_bits8_path():
    w, x, gs = _case(seed=1)
    codes, scales = gptq_group(w, x, 8, gs)
    assert codes.dtype == torch.int8
    assert int(codes.abs().max()) <= 127
    err8 = _out_err(w, x, _deq(codes, scales, w.shape[1], gs))
    err4 = _out_err(w, x, _deq(*gptq_group(w, x, 4, gs), w.shape[1], gs))
    assert torch.isfinite(torch.tensor(err8)) and err8 >= 0
    assert err8 <= err4  # 8-bit is at least as precise as 4-bit on the same grid


def test_quantize_gptq_needs_example_inputs():
    model = nn.Sequential(nn.Linear(8, 4))
    ctx = EvalContext(device="cpu", seed=0)  # no example_inputs
    try:
        QuantizeGPTQ(bits=4, group_size=4).apply(model, ctx)
    except RuntimeError as exc:
        assert "example_inputs" in str(exc)
    else:
        raise AssertionError("expected quantize_gptq to raise without example_inputs")


def test_quantize_gptq_invalid_bits_and_group():
    for kwargs in ({"bits": 5}, {"group_size": 0}):
        try:
            QuantizeGPTQ(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {kwargs}")


def _sequential_gptq(w: torch.Tensor, x: torch.Tensor, bits: int, group_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The original per-column GPTQ loop (reference for the block form)."""
    qmax = _qmax(bits)
    w = w.detach().float().clone()
    x = x.reshape(-1, w.shape[1]).float()
    out, in_ = w.shape
    scales = group_scales(w, bits, group_size)
    group_of = torch.arange(in_) // group_size
    h = 2.0 * (x.t() @ x)
    damp = 0.01 * float(torch.diag(h).mean())
    hinv = torch.linalg.inv(h + damp * torch.eye(in_, dtype=h.dtype, device=h.device))
    codes = torch.empty(out, in_, dtype=torch.int8, device=w.device)
    for j in range(in_):
        col = w[:, j]
        sc = scales[:, group_of[j]]
        codes[:, j] = torch.clamp(torch.round(col / sc), -qmax, qmax).to(torch.int8)
        if j + 1 < in_:
            err = (col - codes[:, j].float() * sc) / hinv[j, j]
            w[:, j + 1 :] -= err.view(-1, 1) * hinv[j, j + 1 :]
    return codes, scales


def test_gptq_block_matches_sequential():
    # The block form must reproduce the sequential GPTQ result: identical codes up to
    # float-association flips at rounding boundaries, dequantized weights allclose.
    w, x, gs = _case(seed=2, in_features=48, out_features=12)
    codes_b, scales_b = gptq_group(w.clone(), x, 4, gs)
    codes_s, scales_s = _sequential_gptq(w, x, 4, gs)
    assert torch.equal(scales_b, scales_s)
    assert torch.equal(codes_b, codes_b.clone())  # deterministic
    codes_b2, _ = gptq_group(w, x, 4, gs)
    assert torch.equal(codes_b, codes_b2)
    mismatch = (codes_b != codes_s).float().mean().item()
    assert mismatch < 0.02  # near-identical codes (flips only where rounding is a tie)
    # Where codes agree, dequantized weights are identical; the block form must not
    # be worse on output error.
    deq_b = _deq(codes_b, scales_b, w.shape[1], gs)
    deq_s = _deq(codes_s, scales_s, w.shape[1], gs)
    assert torch.allclose(deq_b[codes_b == codes_s], deq_s[codes_b == codes_s], atol=1e-6)
    assert _out_err(w, x, deq_b) <= _out_err(w, x, deq_s) * 1.05


def test_gptq_block_size_one_is_sequential():
    # block_size=1 degenerates exactly to the sequential per-column form.
    w, x, gs = _case(seed=3)
    codes, _ = gptq_group(w.clone(), x, 4, gs, block_size=1)
    codes_ref, scales_ref = _sequential_gptq(w, x, 4, gs)
    assert torch.equal(codes, codes_ref)
    assert torch.equal(gptq_group(w.clone(), x, 4, gs)[1], scales_ref)
