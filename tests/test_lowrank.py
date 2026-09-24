from __future__ import annotations

import copy

import torch
import torch.nn as nn

from isoquant.metrics.kl import measure_kl
from isoquant.techniques.quantize_lowrank import QuantizeLowRank
from isoquant.types import EvalContext
from tests.helpers import MiniCausalLM


def _row_int8(weight: torch.Tensor) -> torch.Tensor:
    scale = weight.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
    quantized = torch.clamp(torch.round(weight / scale), -128, 127)
    return quantized * scale


def test_lowrank_residual_beats_direct_int8_on_low_rank_weights():
    torch.manual_seed(0)
    out_features, in_features, rank = 32, 24, 4
    signal = torch.randn(out_features, rank) @ torch.randn(rank, in_features)
    weight = signal + 0.05 * torch.randn(out_features, in_features)

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(in_features, out_features)

    model = Net()
    with torch.no_grad():
        model.fc.weight.copy_(weight)
        model.fc.bias.zero_()

    compressed = QuantizeLowRank(rank=rank).apply(model, EvalContext(device="cpu", seed=0))
    reconstructed = compressed.fc.reconstructed_weight()
    lowrank_error = torch.linalg.norm(reconstructed - weight).item()
    direct_error = torch.linalg.norm(_row_int8(weight) - weight).item()
    assert lowrank_error < direct_error

    x = torch.randn(2, in_features)
    with torch.no_grad():
        got = compressed.fc(x)
        expected = torch.nn.functional.linear(x, reconstructed, compressed.fc.bias)
    assert torch.allclose(got, expected, atol=1e-4)


def test_calibration_kl_is_zero_for_identical_models():
    torch.manual_seed(0)
    model = MiniCausalLM()
    other = copy.deepcopy(model)
    ids = torch.randint(0, 256, (2, 8))
    batch = {"input_ids": ids, "labels": ids}
    stats = measure_kl(model, other, batch, "cpu")
    assert stats["kl_mean"] < 1e-5
    assert stats["kl_max"] < 1e-4


def test_calibration_kl_after_lowrank():
    torch.manual_seed(0)
    original = MiniCausalLM()
    compressed = QuantizeLowRank(rank=16).apply(copy.deepcopy(original), EvalContext(device="cpu", seed=0))
    ids = torch.randint(0, 256, (2, 8))
    batch = {"input_ids": ids, "labels": ids}
    stats = measure_kl(original, compressed, batch, "cpu")
    assert stats["kl_mean"] >= 0.0
