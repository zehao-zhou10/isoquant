from __future__ import annotations

import torch
import torch.nn as nn

from isoquant.registry import list_tasks, list_techniques
from isoquant.techniques.half_precision import HalfPrecision
from isoquant.techniques.identity import Identity
from isoquant.techniques.quantize_dynamic import QuantizeDynamic
from isoquant.types import EvalContext
from tests.helpers import MiniCausalLM


def test_builtin_techniques_registered():
    names = list_techniques()
    for expected in (
        "identity",
        "half_precision",
        "quantize_dynamic",
        "quantize_lowrank",
        "torchao_int8",
        "bitsandbytes_4bit",
        "llama_model",
        "protect_gates",
        "channel_scales",
        "block_hadamard",
        "spectral_energy",
        "hybrid_q4",
        "prune_ffn",
        "prune_magnitude",
    ):
        assert expected in names


def test_builtin_tasks_registered():
    names = list_tasks()
    assert "causal_lm" in names
    assert "llama_server" in names
    assert "tiny_causal_lm" not in names


def test_identity_is_noop():
    model = MiniCausalLM()
    w0 = model.head.weight.detach().clone()
    out = Identity().apply(model, EvalContext(device="cpu", seed=0))
    assert out is model
    assert (out.head.weight == w0).all()


def test_half_precision_casts_weights():
    model = MiniCausalLM()
    HalfPrecision().apply(model, EvalContext(device="cpu", seed=0))
    assert model.head.weight.dtype == torch.float16


def test_dynamic_quant_rewrites_linear():
    model = MiniCausalLM().eval()
    q = QuantizeDynamic().apply(model, EvalContext(device="cpu", seed=0))
    assert type(q.head) is not nn.Linear
