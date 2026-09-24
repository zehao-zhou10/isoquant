from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from isoquant.techniques.prune_ffn import PruneFFN
from isoquant.types import EvalContext


class _FFN(nn.Module):
    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter)
        self.up_proj = nn.Linear(hidden, inter)
        self.down_proj = nn.Linear(inter, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def _params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def test_prune_ffn_keeps_block_valid_and_smaller():
    torch.manual_seed(0)
    model = _FFN(16, 32)
    x = torch.randn(3, 16)
    before = _params(model)
    PruneFFN(keep_fraction=0.5).apply(model, EvalContext(device="cpu", seed=0))
    assert model.gate_proj.out_features == 16
    assert model.up_proj.out_features == 16
    assert model.down_proj.in_features == 16
    assert model.gate_proj.weight.shape == (16, 16)
    assert model.up_proj.weight.shape == (16, 16)
    assert model.down_proj.weight.shape == (16, 16)
    assert _params(model) < before
    assert model(x).shape == (3, 16)


def test_prune_ffn_full_keep_is_a_noop():
    torch.manual_seed(0)
    model = _FFN(16, 32)
    before = {n: tuple(p.shape) for n, p in model.named_parameters()}
    PruneFFN(keep_fraction=1.0).apply(model, EvalContext(device="cpu", seed=0))
    after = {n: tuple(p.shape) for n, p in model.named_parameters()}
    assert before == after


def test_prune_ffn_is_deterministic():
    def build() -> _FFN:
        torch.manual_seed(1)
        return _FFN(16, 32)

    a = build()
    b = build()
    PruneFFN(keep_fraction=0.25).apply(a, EvalContext(device="cpu", seed=0))
    PruneFFN(keep_fraction=0.25).apply(b, EvalContext(device="cpu", seed=0))
    assert torch.equal(a.gate_proj.weight, b.gate_proj.weight)
    assert torch.equal(a.up_proj.weight, b.up_proj.weight)
    assert torch.equal(a.down_proj.weight, b.down_proj.weight)


def test_prune_ffn_keeps_the_dominant_channel():
    model = _FFN(8, 8)
    with torch.no_grad():
        model.gate_proj.weight.zero_()
        model.up_proj.weight.zero_()
        model.gate_proj.weight[0] = 5.0
        model.up_proj.weight[0] = 5.0
    PruneFFN(keep_fraction=0.5).apply(model, EvalContext(device="cpu", seed=0))
    kept_gate = [model.gate_proj.weight[i].abs().sum().item() for i in range(model.gate_proj.out_features)]
    assert max(kept_gate) > 0.0
