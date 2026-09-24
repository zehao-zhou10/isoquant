from __future__ import annotations

import torch

from isoquant.techniques.prune_magnitude import PruneMagnitude
from isoquant.types import EvalContext
from tests.helpers import MiniCausalLM


def test_prune_magnitude_creates_sparsity_preserving_shape():
    torch.manual_seed(0)
    model = MiniCausalLM()
    shapes = {n: tuple(p.shape) for n, p in model.named_parameters()}
    before = sum(int(torch.count_nonzero(p)) for p in model.parameters())
    PruneMagnitude(amount=0.5).apply(model, EvalContext(device="cpu", seed=0))
    after = sum(int(torch.count_nonzero(p)) for p in model.parameters())
    assert after < before
    assert {n: tuple(p.shape) for n, p in model.named_parameters()} == shapes


def test_prune_magnitude_zero_amount_is_a_noop():
    model = MiniCausalLM()
    weight0 = model.head.weight.detach().clone()
    PruneMagnitude(amount=0.0).apply(model, EvalContext(device="cpu", seed=0))
    assert torch.equal(model.head.weight, weight0)
