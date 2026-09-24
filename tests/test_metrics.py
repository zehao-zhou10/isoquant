from __future__ import annotations

import io

import torch
import torch.nn as nn

from isoquant.metrics.size import measure_size
from isoquant.techniques.half_precision import HalfPrecision
from isoquant.types import EvalContext
from tests.helpers import MiniCausalLM


def test_half_precision_reduces_dtype_bytes():
    model = MiniCausalLM()
    before = measure_size(model)
    HalfPrecision().apply(model, EvalContext(device="cpu", seed=0))
    after = measure_size(model)
    assert after["actual_weight_bytes"] < before["actual_weight_bytes"]


def test_state_dict_bytes_positive():
    size = measure_size(MiniCausalLM())
    assert size["state_dict_bytes"] > 0
    assert size["dense_fp32_bytes"] == size["num_params"] * 4


def test_quantized_dtype_counts_as_1_byte():
    class Tiny(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(8, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(x)

    model = torch.ao.quantization.quantize_dynamic(Tiny().eval(), {nn.Linear}, dtype=torch.qint8)
    size = measure_size(model)
    assert size["num_params"] > 0
    assert size["quantized_weight_bytes"] is not None
    assert size["quantized_weight_bytes"] < size["dense_fp32_bytes"]
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    assert buf.tell() > 0
