from __future__ import annotations

import torch
import torch.nn as nn

from isoquant.techniques.lowrank_denoise import LowRankDenoise, decide_cut
from isoquant.types import EvalContext


def _ctx() -> EvalContext:
    return EvalContext(device="cpu", seed=0)


def _wrap(layer: nn.Linear) -> nn.Module:
    model = nn.Module()
    model.linear = layer
    return model


def _structured_linear(in_f: int, out_f: int, rank: int) -> nn.Linear:
    """A Linear with a rank-`rank` core plus a small overfit tail (clear SVD elbow)."""
    layer = nn.Linear(in_f, out_f, bias=False)
    with torch.no_grad():
        core = torch.randn(out_f, rank) @ torch.randn(rank, in_f)
        tail = 0.01 * torch.randn(out_f, in_f)
        layer.weight.copy_(core + tail)
    return layer


class _WiredNet(nn.Module):
    """A real forward pass so the guard can capture the input each Linear receives."""

    def __init__(self) -> None:
        super().__init__()
        self.hidden = nn.Linear(16, 32, bias=False)
        self.proj = nn.Linear(32, 16, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.relu(self.hidden(x)))


def _random_proj_net() -> _WiredNet:
    """A wired net whose in-scope `proj` is full rank, so a cut is a real decision."""
    torch.manual_seed(0)
    net = _WiredNet()
    with torch.no_grad():
        net.proj.weight.copy_(torch.randn(16, 32))
    return net


def test_denoise_keeps_low_rank_core_by_energy():
    torch.manual_seed(0)
    model = _wrap(_structured_linear(64, 32, rank=8))
    step = LowRankDenoise(energy=0.999)
    out = step.apply(model, _ctx())
    record = step.report[0]
    assert isinstance(out.linear, nn.Linear)
    assert 1 <= record["kept_rank"] <= record["total_rank"]
    # A rank-8 core + 1% tail: 99.9% energy is reached by keeping just the core.
    assert record["kept_rank"] <= 12
    assert record["energy_retained"] >= 0.999


def test_denoise_is_in_place_and_stays_linear():
    torch.manual_seed(0)
    layer = _structured_linear(32, 16, rank=4)
    model = _wrap(layer)
    step = LowRankDenoise(energy=0.99)
    out = step.apply(model, _ctx())
    assert out is model
    assert out.linear is layer
    assert isinstance(out.linear, nn.Linear)
    assert step.report[0]["kept_rank"] < step.report[0]["total_rank"]


def test_denoise_reports_high_reliability_on_clear_elbow():
    torch.manual_seed(0)
    model = _wrap(_structured_linear(64, 32, rank=6))
    step = LowRankDenoise(energy=0.999)
    step.apply(model, _ctx())
    record = step.report[0]
    assert record["reliability"] == "high"
    assert record["spectral_gap"] >= 2.0


def test_denoise_relative_floor_mode():
    torch.manual_seed(0)
    model = _wrap(_structured_linear(64, 32, rank=8))
    step = LowRankDenoise(relative_floor=0.1)  # keep singulars >= 10% of the largest
    step.apply(model, _ctx())
    record = step.report[0]
    assert record["kept_rank"] >= 1


def test_denoise_scope_limits_targets():
    torch.manual_seed(0)
    model = nn.Module()
    model.down_proj = _structured_linear(32, 16, rank=4)
    model.other = nn.Linear(32, 16, bias=False)
    step = LowRankDenoise(energy=0.5, scope="down_proj")
    step.apply(model, _ctx())
    names = {r["name"] for r in step.report}
    assert names == {"down_proj"}


def test_denoise_no_in_scope_raises():
    model = nn.Module()
    model.norm = nn.LayerNorm(16)
    try:
        LowRankDenoise(energy=0.99).apply(model, _ctx())
    except RuntimeError as exc:
        assert "no in-scope" in str(exc)
    else:
        raise AssertionError("expected lowrank_denoise to raise")


def test_describe_includes_summary_and_report():
    torch.manual_seed(0)
    model = _wrap(_structured_linear(32, 16, rank=4))
    step = LowRankDenoise(energy=0.99)
    step.apply(model, _ctx())
    description = step.describe()
    assert description["name"] == "lowrank_denoise"
    assert "summary" in description and "report" in description
    assert description["summary"]["n_tensors"] == 1


def test_guard_reverts_when_outputs_move_too_much():
    torch.manual_seed(0)
    net = _WiredNet()
    with torch.no_grad():
        net.proj.weight.copy_(torch.randn(16, 32))  # isotropic: cutting energy moves outputs a lot
    before = net.proj.weight.detach().clone()
    ctx = EvalContext(device="cpu", seed=0, example_inputs={"x": torch.randn(2, 16)})
    step = LowRankDenoise(energy=0.5, guard_max_rel_change=0.01)
    step.apply(net, ctx)
    proj = next(r for r in step.report if r["name"] == "proj")
    assert proj["reverted"] is True
    assert torch.allclose(net.proj.weight, before)


def test_guard_allows_mild_denoise():
    torch.manual_seed(0)
    net = _WiredNet()
    with torch.no_grad():
        net.proj.weight.copy_(torch.randn(16, 4) @ torch.randn(4, 32) + 0.001 * torch.randn(16, 32))
    before = net.proj.weight.detach().clone()
    ctx = EvalContext(device="cpu", seed=0, example_inputs={"x": torch.randn(2, 16)})
    step = LowRankDenoise(energy=0.999, guard_max_rel_change=0.5)
    step.apply(net, ctx)
    proj = next(r for r in step.report if r["name"] == "proj")
    assert proj.get("reverted", False) is False
    assert not torch.allclose(net.proj.weight, before)
    assert proj["kept_rank"] < proj["total_rank"]


def test_invalid_params_raise():
    for kwargs in ({"energy": 0.0}, {"energy": 1.5}, {"relative_floor": 2.0}):
        try:
            LowRankDenoise(**kwargs)
        except ValueError as exc:
            assert "energy" in str(exc) or "relative_floor" in str(exc)
        else:
            raise AssertionError(f"expected ValueError for {kwargs}")


def test_invalid_overfit_params_raise():
    for kwargs in ({"overfit_ratio_min": 0.0}, {"overfit_ratio_min": -1}, {"max_heldout_rel_change": 0.0}):
        try:
            LowRankDenoise(**kwargs)
        except ValueError as exc:
            assert "overfit_ratio_min" in str(exc) or "max_heldout_rel_change" in str(exc)
        else:
            raise AssertionError(f"expected ValueError for {kwargs}")


def test_decide_cut_ratio_semantics():
    # Tail fires 10x more on the train-proxy than held-out: overfit detail -> cut.
    assert decide_cut(0.50, 0.05, overfit_ratio_min=2.0) is True
    # Tail fires equally on both: generalizing structure -> keep.
    assert decide_cut(0.10, 0.10, overfit_ratio_min=2.0) is False
    # Favorable ratio but a large held-out footprint: safety floor blocks -> keep.
    assert decide_cut(0.50, 0.05, overfit_ratio_min=2.0, max_heldout_rel_change=0.01) is False
    # Favorable ratio and held-out footprint within the floor -> cut.
    assert decide_cut(0.50, 0.05, overfit_ratio_min=2.0, max_heldout_rel_change=0.20) is True


def test_overfit_mode_cuts_when_thresholds_allow():
    torch.manual_seed(0)
    net = _random_proj_net()
    before = net.proj.weight.detach().clone()
    ctx = EvalContext(device="cpu", seed=0, example_inputs={"x": torch.randn(4, 16)})
    step = LowRankDenoise(energy=0.5, scope="proj", overfit_ratio_min=1e-6, max_heldout_rel_change=1.0)
    step.apply(net, ctx)
    proj = step.report[0]
    assert proj["decision"] == "cut"
    assert proj["kept_rank"] < proj["total_rank"]
    assert "overfit_ratio" in proj and "rel_tail_train" in proj and "rel_tail_hold" in proj
    assert not torch.allclose(net.proj.weight, before)


def test_overfit_mode_keeps_general_structure():
    torch.manual_seed(0)
    net = _random_proj_net()
    before = net.proj.weight.detach().clone()
    ctx = EvalContext(device="cpu", seed=0, example_inputs={"x": torch.randn(4, 16)})
    step = LowRankDenoise(energy=0.5, scope="proj", overfit_ratio_min=1e9)
    step.apply(net, ctx)
    proj = step.report[0]
    assert proj["decision"] == "kept-general"
    assert torch.allclose(net.proj.weight, before)


def test_overfit_mode_safety_floor_blocks():
    torch.manual_seed(0)
    net = _random_proj_net()
    before = net.proj.weight.detach().clone()
    ctx = EvalContext(device="cpu", seed=0, example_inputs={"x": torch.randn(4, 16)})
    step = LowRankDenoise(energy=0.5, scope="proj", overfit_ratio_min=1e-6, max_heldout_rel_change=1e-9)
    step.apply(net, ctx)
    proj = step.report[0]
    assert proj["decision"] == "kept-general"
    assert proj["rel_tail_hold"] > 1e-9
    assert torch.allclose(net.proj.weight, before)


def test_overfit_mode_uses_explicit_train_hold_splits():
    torch.manual_seed(0)
    net = _random_proj_net()
    # No example_inputs, only explicit splits -> proves the explicit path is exercised.
    ctx = EvalContext(
        device="cpu",
        seed=0,
        train_inputs={"x": torch.randn(4, 16)},
        heldout_inputs={"x": torch.randn(4, 16)},
    )
    step = LowRankDenoise(energy=0.5, scope="proj", overfit_ratio_min=1e-6, max_heldout_rel_change=1.0)
    step.apply(net, ctx)
    proj = step.report[0]
    assert proj["decision"] in {"cut", "kept-general"}
    assert "overfit_ratio" in proj


def test_overfit_mode_requires_inputs():
    torch.manual_seed(0)
    net = _random_proj_net()
    ctx = EvalContext(device="cpu", seed=0)  # no example / train / held-out inputs
    step = LowRankDenoise(energy=0.5, scope="proj", overfit_ratio_min=1.5)
    try:
        step.apply(net, ctx)
    except RuntimeError as exc:
        assert "train_inputs" in str(exc)
    else:
        raise AssertionError("expected lowrank_denoise overfit mode to raise without inputs")
