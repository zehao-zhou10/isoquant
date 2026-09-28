from __future__ import annotations

import torch
import torch.nn as nn

from isoquant.metrics.size import measure_size
from isoquant.techniques.quant_grid import GroupIntLinear, LowRankQuantLinear
from isoquant.techniques.quantize_gptq import gptq_group
from isoquant.techniques.quantize_svdquant import (
    QuantizeSVDQuant,
    svdquant_group,
    svdquant_group_linear,
)
from isoquant.types import EvalContext


def _deq(codes: torch.Tensor, scales: torch.Tensor, in_features: int, group_size: int) -> torch.Tensor:
    return codes.float() * scales[:, torch.arange(in_features) // group_size]


def _out_err(w: torch.Tensor, x: torch.Tensor, wq: torch.Tensor) -> float:
    return float(((x @ (w - wq).t()) ** 2).sum())


def _outlier_block(seed: int, out: int = 4, inn: int = 8, gs: int = 8):
    """A clean rank-2 outlier block (10x) plus small noise; activations lean on the block."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    w = 10.0 * (torch.randn(out, 2, generator=g) @ torch.randn(2, inn, generator=g)) + 0.1 * torch.randn(
        out, inn, generator=g
    )
    x = torch.randn(128, inn, generator=g)
    x[:, 0] = 5.0 * x[:, 0]
    x[:, 1] = 5.0 * x[:, 1]
    return w, x, gs


def _mild_outliers(seed: int, out: int = 32, inn: int = 64, gs: int = 8):
    """Full-rank weight with a few large-magnitude outlier channels; activations use them."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    w = torch.randn(out, inn, generator=g)
    oc = [inn // 4, inn // 2, inn - 1]
    w[:, oc] = 8.0 * w[:, oc]
    x = torch.randn(256, inn, generator=g)
    x[:, oc] = 3.0 * x[:, oc]
    return w, x, gs


def _svdquant_err(w: torch.Tensor, x: torch.Tensor, gs: int, rank: int) -> float:
    U, V, codes, scales = svdquant_group(w, x, 4, gs, rank)
    return _out_err(w, x, (U @ V) + _deq(codes, scales, w.shape[1], gs))


def _gptq_err(w: torch.Tensor, x: torch.Tensor, gs: int) -> float:
    codes, scales = gptq_group(w, x, 4, gs)
    return _out_err(w, x, _deq(codes, scales, w.shape[1], gs))


def test_svdquant_beats_gptq_on_outliers():
    w, x, gs = _outlier_block(seed=0)
    assert _svdquant_err(w, x, gs, rank=2) < 0.5 * _gptq_err(w, x, gs)


def test_svdquant_reliably_beats_gptq():
    wins = 0
    n = 15
    for seed in range(n):
        w, x, gs = _mild_outliers(seed)
        if _svdquant_err(w, x, gs, rank=8) < _gptq_err(w, x, gs):
            wins += 1
    assert wins >= 0.9 * n


def test_svdquant_decomposition_matches_gptq_residual():
    w, x, gs = _outlier_block(seed=0)
    U, V, codes, scales = svdquant_group(w, x, 4, gs, rank=2)
    residual = w - (U @ V)
    ref_codes, ref_scales = gptq_group(residual, x, 4, gs)
    assert torch.equal(codes, ref_codes)
    assert torch.allclose(scales, ref_scales, atol=1e-6)


def test_svdquant_rank0_equals_gptq():
    w, x, gs = _mild_outliers(seed=1)
    # gptq_group may alias-mutate an fp32 input: compare against the unmutated weight.
    w0 = w.clone()
    U, V, codes, scales = svdquant_group(w, x, 4, gs, rank=0)
    assert U.shape[1] == 0
    ref_codes, ref_scales = gptq_group(w0, x, 4, gs)
    assert torch.equal(codes, ref_codes)
    assert torch.allclose(scales, ref_scales, atol=1e-6)


def test_lowrankquantlinear_forward_and_on_grid():
    w, x, gs = _mild_outliers(seed=0, out=16, inn=32)
    lin = nn.Linear(w.shape[1], w.shape[0], bias=False)
    with torch.no_grad():
        lin.weight.copy_(w)
    mod = svdquant_group_linear(lin, x, 4, gs, rank=4)
    assert isinstance(mod, LowRankQuantLinear)
    wq = mod.reconstructed_weight()
    assert tuple(wq.shape) == (w.shape[0], w.shape[1])
    # The residual (wq minus the low-rank branch) is on the per-group int grid.
    residual = wq - mod.low_rank()
    group_of = torch.arange(w.shape[1]) // gs
    ratios = residual / mod.scale.float()[:, group_of]
    assert torch.allclose(ratios, torch.round(ratios), atol=1e-4)
    # Forward matches the reconstructed (low-rank + dequantized residual) weight.
    assert torch.allclose(mod(x), x @ wq.t())


def test_lowrankquantlinear_size_is_honest():
    # Larger layer so the low-rank branch is a small fraction (real compression).
    in_features, out_features, rank, gs = 256, 128, 16, 64
    g = torch.Generator().manual_seed(0)
    w = torch.randn(out_features, in_features, generator=g)
    x = torch.randn(64, in_features, generator=g)
    mod = svdquant_group_linear(nn.Linear(in_features, out_features, bias=False), x, 4, gs, rank=rank)
    sz = measure_size(mod)
    assert sz["num_params"] == in_features * out_features
    assert sz["quantized_weight_bytes"] is not None
    assert sz["actual_weight_bytes"] < sz["dense_fp32_bytes"]
    # ...and strictly larger than a bare per-group grid (the low-rank branch adds substrate).
    codes, scales = gptq_group(w, x, 4, gs)
    bare = GroupIntLinear(in_features, out_features, 4, gs, bias=False)
    bare.load(codes, scales, None)
    assert sz["actual_weight_bytes"] > measure_size(bare)["actual_weight_bytes"]


def test_quantize_svdquant_technique_wiring():
    w, x, gs = _mild_outliers(seed=2, out=16, inn=32)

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
    out = QuantizeSVDQuant(bits=4, group_size=gs, rank=4).apply(model, ctx)
    assert isinstance(out.fc, LowRankQuantLinear)
    assert tuple(out.fc.reconstructed_weight().shape) == (w.shape[0], w.shape[1])
    assert tuple(out(x).shape) == (x.shape[0], w.shape[0])


def test_quantize_svdquant_needs_example_inputs():
    model = nn.Sequential(nn.Linear(8, 4))
    try:
        QuantizeSVDQuant(bits=4, group_size=4, rank=2).apply(model, EvalContext(device="cpu", seed=0))
    except RuntimeError as exc:
        assert "example_inputs" in str(exc)
    else:
        raise AssertionError("expected svdquant to raise without example_inputs")


def test_quantize_svdquant_invalid_params():
    for kwargs in ({"bits": 5}, {"group_size": 0}, {"rank": 0}):
        try:
            QuantizeSVDQuant(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {kwargs}")
