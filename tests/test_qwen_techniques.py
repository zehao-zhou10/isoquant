from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from isoquant.qwen38 import (
    causal_conv_step,
    classify_tensor,
    gated_delta_update,
    gqa_token,
    kv_bytes_per_token,
    partial_rope,
    recurrent_state_bytes,
)
from isoquant.techniques.block_hadamard import BlockHadamard
from isoquant.techniques.channel_scales import ChannelScales
from isoquant.techniques.hybrid_q4 import HybridQ4
from isoquant.techniques.protect_gates import ProtectGates
from isoquant.techniques.quant_grid import (
    IntLinear,
    block_hadamard,
    column_scales,
    fitting_hadamard_block,
    fwht_last,
    pack_int4,
    quantize_per_row,
    unpack_int4,
)
from isoquant.techniques.spectral_energy import SpectralEnergy, rank_for_energy
from isoquant.types import EvalContext


class _LinearAttn(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.in_proj_a = nn.Linear(16, 4, bias=False)
        self.in_proj_qkv = nn.Linear(16, 16, bias=False)
        self.conv1d = nn.Conv1d(4, 4, kernel_size=4)


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear_attn = _LinearAttn()
        self.down_proj = nn.Linear(16, 16, bias=False)
        self.lm_head = nn.Linear(16, 8, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.down_proj(self.linear_attn.in_proj_qkv(x)))


def test_tensor_roles_split_recurrence_from_bulk():
    assert (
        classify_tensor("model.language_model.layers.52.linear_attn.conv1d.weight")
        == "recurrence"
    )
    assert classify_tensor("blk.52.ssm_conv1d.weight") == "recurrence"
    assert (
        classify_tensor("model.language_model.layers.1.linear_attn.in_proj_a.weight")
        == "recurrence"
    )
    assert (
        classify_tensor("model.language_model.layers.1.linear_attn.in_proj_b.weight")
        == "recurrence"
    )
    assert (
        classify_tensor("model.language_model.layers.1.linear_attn.in_proj_qkv.weight")
        == "gdn_proj"
    )
    assert (
        classify_tensor("model.language_model.layers.1.linear_attn.in_proj_z.weight")
        == "output_gate"
    )
    assert classify_tensor("model.language_model.layers.3.self_attn.q_proj.weight") == "full_attn"
    assert classify_tensor("blk.3.attn_output.weight") == "full_attn"
    assert classify_tensor("model.language_model.layers.3.mlp.down_proj.weight") == "ffn"
    assert classify_tensor("blk.3.ffn_down.weight") == "ffn"
    assert classify_tensor("model.language_model.layers.0.input_layernorm.weight") == "norm"
    assert classify_tensor("lm_head.weight") == "lm_head"
    assert classify_tensor("output.weight") == "lm_head"
    assert recurrent_state_bytes() == 48 * 128 * 128 * 4 * 48
    assert kv_bytes_per_token() == 16 * 2 * 4 * 256 * 2


def test_conv_and_delta_keep_a_fixed_size_state():
    weight = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    history = torch.zeros(1, 3)
    y, shifted = causal_conv_step(history, torch.tensor([3.0]), weight)
    assert y.item() == 3.0
    assert shifted.shape == history.shape

    oldest = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    y_old, shifted = causal_conv_step(torch.tensor([[4.0, 0.0, 0.0]]), torch.tensor([1.0]), oldest)
    assert y_old.item() == 4.0
    assert torch.equal(shifted, torch.tensor([[0.0, 0.0, 1.0]]))

    heads, d_v, d_k = 2, 4, 4
    state = torch.zeros(1, heads, d_v, d_k)
    k = torch.zeros(1, heads, d_k)
    k[..., 0] = 1
    v = torch.zeros(1, heads, d_v)
    v[..., 1] = 3
    alpha = torch.ones(1, heads, 1)
    beta = torch.ones(1, heads, 1)
    written, out = gated_delta_update(state, k, k, v, alpha, beta)
    assert written.shape == state.shape
    assert torch.allclose(written[0, 0, 1, 0], torch.tensor(3.0))
    assert torch.allclose(out, v)
    decayed, _ = gated_delta_update(
        written,
        k,
        k,
        v,
        torch.full((1, heads, 1), 0.5),
        torch.zeros(1, heads, 1),
    )
    assert torch.allclose(decayed, 0.5 * written)


def test_partial_rope_and_gqa():
    q = torch.randn(2, 8)
    k = torch.randn(2, 8)
    q0, k0 = partial_rope(q, k, position=0, rotary_dim=4)
    assert torch.allclose(q0, q)
    assert torch.allclose(k0, k)
    q1, _ = partial_rope(q, k, position=3, rotary_dim=4)
    assert torch.allclose(q1[..., 4:], q[..., 4:])
    assert not torch.allclose(q1[..., :4], q[..., :4])

    query = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    keys = torch.tensor([[[1.0, 0.0]]])
    values = torch.tensor([[[0.0, 5.0]]])
    attended = gqa_token(query, keys, values)
    assert torch.allclose(attended, values.expand(2, 1, 2).reshape(2, 2))


def test_int4_pack_and_hadamard_is_an_involution():
    q = torch.tensor([[-7, -1, 0, 7]], dtype=torch.int8)
    assert torch.equal(unpack_int4(pack_int4(q), 4), q)
    vector = torch.randn(16)
    assert torch.allclose(fwht_last(fwht_last(vector)), vector, atol=1e-5)
    assert fitting_hadamard_block(5120, 128) == 128


def test_hadamard_matmul_matches_and_beats_a_spike():
    weight = torch.randn(8, 16)
    rotated = block_hadamard(weight, 8)
    x = torch.randn(2, 16)
    plain = x @ weight.T
    spread = block_hadamard(x, 8) @ rotated.T
    assert torch.allclose(plain, spread, atol=1e-4)

    # One heavy column plus mid-size entries. Per-row absmax spends the whole
    # nibble on the spike and snaps the rest toward zero.
    spiked = torch.full((32, 32), 0.45)
    spiked[:, 0] = 12
    naive_q, naive_scale = quantize_per_row(spiked, 4)
    naive = naive_q.float() * naive_scale
    scales = column_scales(spiked, 0.5)
    scaled_q, scaled_scale = quantize_per_row(spiked / scales.view(1, -1), 4)
    scaled = (scaled_q.float() * scaled_scale) * scales.view(1, -1)
    naive_err = torch.mean((naive - spiked) ** 2).item()
    assert torch.mean((scaled - spiked) ** 2).item() < naive_err

    rotated_q, rotated_scale = quantize_per_row(block_hadamard(spiked, 32), 4)
    unrotated = block_hadamard(rotated_q.float() * rotated_scale, 32)
    assert torch.mean((unrotated - spiked) ** 2).item() < naive_err


def test_protect_gates_and_hybrid_assign_bits_by_role():
    ctx = EvalContext(device="cpu", seed=0)
    protected = ProtectGates().apply(_Block(), ctx)
    assert isinstance(protected.linear_attn.in_proj_a, IntLinear)
    assert protected.linear_attn.in_proj_a.bits == 8
    assert protected.linear_attn.in_proj_qkv.bits == 4
    assert protected.down_proj.bits == 4
    assert protected.lm_head.bits == 8
    assert isinstance(protected.linear_attn.conv1d, nn.Conv1d)

    hybrid = HybridQ4(incoherence="hadamard", hadamard_block=8).apply(_Block(), ctx)
    assert hybrid.down_proj.hadamard_block == 8
    assert hybrid.linear_attn.in_proj_a.hadamard_block == 0
    x = torch.randn(2, 16)
    reference = F.linear(x, hybrid.down_proj.reconstructed_weight())
    assert torch.allclose(hybrid.down_proj(x), reference, atol=1e-4)
    assert hybrid.lm_head(hybrid.down_proj(hybrid.linear_attn.in_proj_qkv(x))).shape == (2, 8)

    spiked = _Block()
    with torch.no_grad():
        spiked.down_proj.weight.zero_()
        spiked.down_proj.weight[:, 0] = 5
    scaled = ChannelScales(alpha=0.5).apply(spiked, ctx)
    assert float(scaled.down_proj.channel_scale[0]) > float(scaled.down_proj.channel_scale[1])

    dense = BlockHadamard(block=8).apply(_Block(), ctx)
    assert dense.linear_attn.in_proj_a.bits == 4
    assert dense.linear_attn.in_proj_a.hadamard_block == 8


def test_spectral_energy_keeps_a_declared_fraction():
    singular = torch.tensor([10.0, 1.0, 0.1, 0.01])
    assert rank_for_energy(singular, 0.99) == 1
    assert rank_for_energy(singular, 0.995) == 2

    torch.manual_seed(0)
    out, inn, rank = 40, 36, 4
    signal = torch.randn(out, rank) @ torch.randn(rank, inn)
    noisy = signal + 0.01 * torch.randn(out, inn)

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(inn, out, bias=False)

    model = Net()
    with torch.no_grad():
        model.fc.weight.copy_(noisy)
    SpectralEnergy(energy=0.999).apply(model, EvalContext(device="cpu", seed=0))
    assert model.fc.weight.shape == noisy.shape
    assert torch.linalg.norm(model.fc.weight - signal) < torch.linalg.norm(noisy - signal)
