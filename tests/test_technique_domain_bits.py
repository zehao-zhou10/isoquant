from __future__ import annotations

import torch
import torch.nn as nn

from isoquant.qwen38 import classify_tensor
from isoquant.techniques.quant_grid import VQLinear
from isoquant.techniques.quantize_awq import QuantizeAWQ
from isoquant.techniques.quantize_gptq import QuantizeGPTQ
from isoquant.techniques.quantize_svdquant import QuantizeSVDQuant
from isoquant.techniques.quantize_vq import QuantizeVQ
from isoquant.types import EvalContext

# Layer names chosen to land on the Qwen 3.8 27B hybrid roles the project cares about:
#   in_proj_a / in_proj_b  -> recurrence  (int8: rounding feeds the recurrent state every token)
#   in_proj_z              -> output_gate (int8 only when protected)
#   gate_proj / down_proj  -> ffn         (int4 baseline)
#   lm_head                -> lm_head     (int8: rounding lands directly in the logits)


class HybridTiny(nn.Module):
    def __init__(self, d: int = 16, v: int = 32) -> None:
        super().__init__()
        self.in_proj_a = nn.Linear(d, d, bias=False)
        self.in_proj_b = nn.Linear(d, d, bias=False)
        self.in_proj_z = nn.Linear(d, d, bias=False)
        self.gate_proj = nn.Linear(d, 2 * d, bias=False)
        self.down_proj = nn.Linear(2 * d, d, bias=False)
        self.lm_head = nn.Linear(d, v, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj_a(x) + self.in_proj_b(x) + self.in_proj_z(x)
        h = self.down_proj(torch.nn.functional.silu(self.gate_proj(h)))
        return self.lm_head(h)


def _bits_of(module: nn.Module) -> int | None:
    sd = dict(module.state_dict())
    if "qweight" in sd:
        return 8
    if "packed_weight" in sd:
        return 4
    return None


def _ctx(d: int = 16) -> EvalContext:
    g = torch.Generator().manual_seed(0)
    x = torch.randn(64, d, generator=g)
    return EvalContext(device="cpu", seed=0, example_inputs={"x": x})


def test_role_names_map_as_expected():
    assert classify_tensor("in_proj_a") == "recurrence"
    assert classify_tensor("in_proj_b") == "recurrence"
    assert classify_tensor("in_proj_z") == "output_gate"
    assert classify_tensor("gate_proj") == "ffn"
    assert classify_tensor("down_proj") == "ffn"
    assert classify_tensor("lm_head") == "lm_head"


def test_gptq_domain_bits():
    model = HybridTiny()
    out = QuantizeGPTQ(bits=4, group_size=8).apply(model, _ctx())
    # recurrence + lm_head -> int8 ; ffn + output_gate -> int4
    assert _bits_of(out.in_proj_a) == 8
    assert _bits_of(out.in_proj_b) == 8
    assert _bits_of(out.lm_head) == 8
    assert _bits_of(out.gate_proj) == 4
    assert _bits_of(out.down_proj) == 4
    assert _bits_of(out.in_proj_z) == 4


def test_gptq_protect_output_gate():
    model = HybridTiny()
    out = QuantizeGPTQ(bits=4, group_size=8, protect_output_gate=True).apply(model, _ctx())
    assert _bits_of(out.in_proj_z) == 8
    assert _bits_of(out.gate_proj) == 4


def test_awq_domain_bits():
    model = HybridTiny()
    out = QuantizeAWQ(bits=4, group_size=8, alpha=0.7).apply(model, _ctx())
    assert _bits_of(out.in_proj_a) == 8
    assert _bits_of(out.lm_head) == 8
    assert _bits_of(out.gate_proj) == 4
    assert _bits_of(out.in_proj_z) == 4
    out2 = QuantizeAWQ(bits=4, group_size=8, alpha=0.7, protect_output_gate=True).apply(HybridTiny(), _ctx())
    assert _bits_of(out2.in_proj_z) == 8


def test_svdquant_domain_bits():
    model = HybridTiny()
    out = QuantizeSVDQuant(bits=4, group_size=8, rank=4).apply(model, _ctx())
    assert _bits_of(out.in_proj_a) == 8
    assert _bits_of(out.lm_head) == 8
    assert _bits_of(out.gate_proj) == 4
    assert _bits_of(out.in_proj_z) == 4
    out2 = QuantizeSVDQuant(bits=4, group_size=8, rank=4, protect_output_gate=True).apply(HybridTiny(), _ctx())
    assert _bits_of(out2.in_proj_z) == 8


def test_vq_keeps_protected_layers_full_precision():
    model = HybridTiny()
    out = QuantizeVQ(sub_size=4, codebook_size=64, iters=8).apply(model, _ctx())
    # error-amplifying layers are left un-compressed
    assert isinstance(out.in_proj_a, nn.Linear)
    assert isinstance(out.in_proj_b, nn.Linear)
    assert isinstance(out.lm_head, nn.Linear)
    # big matmuls get the codebook
    assert isinstance(out.gate_proj, VQLinear)
    assert isinstance(out.down_proj, VQLinear)
    assert isinstance(out.in_proj_z, VQLinear)


def test_vq_protect_output_gate():
    model = HybridTiny()
    out = QuantizeVQ(sub_size=4, codebook_size=64, iters=8, protect_output_gate=True).apply(model, _ctx())
    assert isinstance(out.in_proj_z, nn.Linear)
    assert isinstance(out.gate_proj, VQLinear)
