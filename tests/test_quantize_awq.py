from __future__ import annotations

import torch
import torch.nn as nn

from isoquant.metrics.size import measure_size
from isoquant.techniques.quant_grid import AWQLinear, GroupIntLinear
from isoquant.techniques.quantize_awq import (
    QuantizeAWQ,
    awq_channel_scale,
    awq_group,
    awq_group_linear,
)
from isoquant.types import EvalContext


def _polluter(seed: int, out: int = 8, inn: int = 8, gs: int = 8):
    """Channel 0 = signal (moderate weight, big activation); channel 1 = polluter (huge weight, tiny activation)."""
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    w = torch.randn(out, inn, generator=g)
    w[:, 1] = 10.0 * w[:, 1]  # polluter: huge weight
    x = torch.randn(512, inn, generator=g)
    x[:, 0] = 6.0 * x[:, 0]  # signal: big activation
    x[:, 1] = 0.01 * x[:, 1]  # polluter: tiny activation
    return w, x, gs


def _awq_err(w: torch.Tensor, x: torch.Tensor, gs: int, alpha: float) -> float:
    codes, scale, cs = awq_group(w, x, 4, gs, alpha)
    deq = codes.float() * scale[:, torch.arange(w.shape[1]) // gs]
    y = (x / cs) @ deq.t()
    return float(((x @ w.t() - y) ** 2).sum())


def test_awq_beats_plain_on_polluters():
    w, x, gs = _polluter(0)
    assert _awq_err(w, x, gs, 0.7) < 0.5 * _awq_err(w, x, gs, 0.0)


def test_awq_reliably_beats_plain():
    wins = 0
    n = 15
    for seed in range(n):
        w, x, gs = _polluter(seed)
        if _awq_err(w, x, gs, 0.7) < _awq_err(w, x, gs, 0.0):
            wins += 1
    assert wins >= 0.9 * n


def test_awq_channel_scale_is_relative_and_bounded():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(128, 16, generator=g)
    x[:, 3] = 8.0 * x[:, 3]  # salient channel
    s = awq_channel_scale(x, 0.7)
    assert tuple(s.shape) == (16,)
    assert int(s.argmax()) == 3
    assert float(s.max()) == 1.0
    assert float(s.min()) >= 0.0


def test_awqlinear_forward_and_on_grid():
    w, x, gs = _polluter(0, out=16, inn=32)
    lin = nn.Linear(w.shape[1], w.shape[0], bias=False)
    with torch.no_grad():
        lin.weight.copy_(w)
    mod = awq_group_linear(lin, x, 4, gs, 0.7)
    assert isinstance(mod, AWQLinear)
    deq = mod.dequant_residual()
    wq = mod.reconstructed_weight()
    assert tuple(wq.shape) == (w.shape[0], w.shape[1])
    # On-grid: stored residual is an integer multiple of its group's scale.
    group_of = torch.arange(w.shape[1]) // gs
    ratios = deq / mod.scale.float()[:, group_of]
    assert torch.allclose(ratios, torch.round(ratios), atol=1e-4)
    # Forward divides the activation by the channel scale, then applies the residual.
    assert torch.allclose(mod(x), (x / mod.channel_scale) @ deq.t())
    # Reconstructed weight is the residual divided by the channel scale.
    assert torch.allclose(wq, deq / mod.channel_scale.view(1, -1))


def test_awqlinear_size_is_honest():
    in_features, out_features, gs = 256, 128, 64
    g = torch.Generator().manual_seed(0)
    w = torch.randn(out_features, in_features, generator=g)
    x = torch.randn(64, in_features, generator=g)
    mod = awq_group_linear(nn.Linear(in_features, out_features, bias=False), x, 4, gs, 0.7)
    sz = measure_size(mod)
    assert sz["num_params"] == in_features * out_features
    assert sz["quantized_weight_bytes"] is not None
    assert sz["actual_weight_bytes"] < sz["dense_fp32_bytes"]
    # ...and strictly larger than a bare per-group grid (the per-channel scale adds substrate).
    codes, scale, _ = awq_group(w, x, 4, gs, 0.0)
    bare = GroupIntLinear(in_features, out_features, 4, gs, bias=False)
    bare.load(codes, scale, None)
    assert sz["actual_weight_bytes"] > measure_size(bare)["actual_weight_bytes"]


def test_quantize_awq_technique_wiring():
    w, x, gs = _polluter(2, out=16, inn=32)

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
    out = QuantizeAWQ(bits=4, group_size=gs, alpha=0.7).apply(model, ctx)
    assert isinstance(out.fc, AWQLinear)
    assert tuple(out.fc.reconstructed_weight().shape) == (w.shape[0], w.shape[1])
    assert tuple(out(x).shape) == (x.shape[0], w.shape[0])


def test_quantize_awq_bits8_path():
    w, x, gs = _polluter(1)
    codes, scale, cs = awq_group(w, x, 8, gs, 0.7)
    assert codes.dtype == torch.int8
    assert int(codes.abs().max()) <= 127
    deq = codes.float() * scale[:, torch.arange(w.shape[1]) // gs]
    assert torch.isfinite(torch.tensor(float(((x / cs) @ deq.t()).abs().sum())))


def test_quantize_awq_needs_example_inputs():
    model = nn.Sequential(nn.Linear(8, 4))
    try:
        QuantizeAWQ(bits=4, group_size=4, alpha=0.7).apply(model, EvalContext(device="cpu", seed=0))
    except RuntimeError as exc:
        assert "example_inputs" in str(exc)
    else:
        raise AssertionError("expected quantize_awq to raise without example_inputs")


def test_quantize_awq_invalid_params():
    for kwargs in ({"bits": 5}, {"group_size": 0}, {"alpha": 0.0}, {"alpha": 1.5}):
        try:
            QuantizeAWQ(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {kwargs}")
