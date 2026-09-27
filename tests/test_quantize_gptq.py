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
    eg = _out_err(w, x, _deq(*gptq_group(w, x, 4, gs), w.shape[1], gs))
    ea = _out_err(w, x, _deq(*_absmax_group(w, 4, gs), w.shape[1], gs))
    assert eg < 0.8 * ea  # GPTQ is at least 20% better on this anisotropic case


def test_gptq_group_reliably_not_worse():
    better = 0
    n = 12
    for seed in range(n):
        w, x, gs = _case(seed=seed)
        eg = _out_err(w, x, _deq(*gptq_group(w, x, 4, gs), w.shape[1], gs))
        ea = _out_err(w, x, _deq(*_absmax_group(w, 4, gs), w.shape[1], gs))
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
