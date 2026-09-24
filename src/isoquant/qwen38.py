"""Qwen3.8-27B shapes, tensor roles, and the two token-mixers.

The 27B is a dense hybrid, not a plain Transformer. Sixty-four blocks repeat
`Gated DeltaNet → SwiGLU`, `Gated DeltaNet → SwiGLU`, `Gated DeltaNet → SwiGLU`,
`Gated Attention → SwiGLU`. The functions here are the recurrence and the
matmul identities those blocks actually compute, small enough to test without
loading the checkpoint.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

N_LAYERS = 64
HIDDEN = 5120
VOCAB = 248_320
FULL_ATTENTION_INTERVAL = 4
N_GDN_LAYERS = 48
N_FULL_LAYERS = 16
GDN_QK_HEADS = 16
GDN_V_HEADS = 48
GDN_HEAD_DIM = 128
CONV_KERNEL = 4
FULL_Q_HEADS = 24
FULL_KV_HEADS = 4
FULL_HEAD_DIM = 256
ROPE_DIM = 64
PARTIAL_ROTARY_FACTOR = 0.25
ROPE_THETA = 10_000_000.0
MROPE_SECTION = (11, 11, 10)  # complex pairs: time, height, width (sums to 32 = ROPE_DIM / 2)
FFN_INTERMEDIATE = 17_408
CONTEXT = 262_144
STATE_DTYPE_BYTES = 4  # recurrent accumulator is float32

# Small projections and the depthwise conv. Rounding these changes the
# accumulator every token. The big QKV / out / SwiGLU matrices do not.
_RECURRENCE_MARKERS = (
    "conv1d",
    "ssm_conv",
    "in_proj_a",
    "in_proj_b",
    "ssm_a",
    "ssm_beta",
    "A_log",
    "dt_bias",
    "ssm_dt",
)
_OUTPUT_GATE_MARKERS = ("in_proj_z", "ssm_z")
_EMBED_MARKERS = ("embed_tokens", "token_embd")
_VISION_MARKERS = ("visual.", "vision_tower", "multi_modal_projector", "mm_projector")
_FFN_MARKERS = ("gate_proj", "up_proj", "down_proj", "ffn_gate", "ffn_up", "ffn_down")
_FULL_ATTN_MARKERS = (
    "self_attn.",
    "attn_q.",
    "attn_k.",
    "attn_v.",
    "attn_output",
    "attn_qkv",
)
_GDN_PROJ_MARKERS = ("in_proj_qkv", "linear_attn.out_proj", "ssm_in", "ssm_out")


def classify_tensor(name: str) -> str:
    """Bucket a HF or GGUF tensor name by what rounding it does to the model."""
    if any(marker in name for marker in _VISION_MARKERS):
        return "vision"
    if any(marker in name for marker in _EMBED_MARKERS):
        return "embedding"
    # GGUF names the logits matrix "output.weight". "attn_output.weight" is a projection.
    if "lm_head" in name or name == "output.weight":
        return "lm_head"
    if any(marker in name for marker in _RECURRENCE_MARKERS):
        return "recurrence"
    if any(marker in name for marker in _OUTPUT_GATE_MARKERS):
        return "output_gate"
    if "norm" in name:
        return "norm"
    if any(marker in name for marker in _FFN_MARKERS):
        return "ffn"
    if any(marker in name for marker in _FULL_ATTN_MARKERS):
        return "full_attn"
    if any(marker in name for marker in _GDN_PROJ_MARKERS) or "linear_attn" in name:
        return "gdn_proj"
    return "other"


def recurrent_state_bytes() -> int:
    """Float32 GDN state for every linear-attention layer. Independent of context length."""
    per_layer = GDN_V_HEADS * GDN_HEAD_DIM * GDN_HEAD_DIM * STATE_DTYPE_BYTES
    return per_layer * N_GDN_LAYERS


def kv_bytes_per_token(dtype_bytes: int = 2) -> int:
    """KV cache bytes added by one new token. Only the 16 full-attention layers store it."""
    return N_FULL_LAYERS * 2 * FULL_KV_HEADS * FULL_HEAD_DIM * dtype_bytes


def l2_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    return x / x.norm(dim=dim, keepdim=True).clamp_min(eps)


def causal_conv_step(
    history: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One depthwise causal conv step. Kernel width is ``weight.shape[-1]``.

    ``history`` is ``[channels, kernel - 1]``, oldest first. ``weight[..., -1]``
    multiplies the current token and ``weight[..., 0]`` multiplies the oldest.
    The returned history has the same shape as the input history.
    """
    window = torch.cat([history, x.unsqueeze(-1)], dim=-1)
    y = (window * weight).sum(dim=-1)
    return y, window[..., 1:]


def gated_delta_update(
    state: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One Gated DeltaNet step.

    ``state`` is ``[batch, heads, d_v, d_k]`` and stays that shape.
    ``alpha`` in (0, 1) is the decay, ``beta`` in (0, 1) is the write strength.
    Queries and keys are L2-normalized by the caller.

    ``S_t = α S (I − β k kᵀ) + β v kᵀ``, then ``o = S q``.
    """
    decayed = alpha.unsqueeze(-1) * state
    read = torch.einsum("bhvk,bhk->bhv", decayed, k)
    delta = beta * (v - read)
    updated = decayed + torch.einsum("bhv,bhk->bhvk", delta, k)
    out = torch.einsum("bhvk,bhk->bhv", updated, q)
    return updated, out


def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * up


def partial_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    position: int,
    rotary_dim: int,
    theta: float = ROPE_THETA,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate only the first ``rotary_dim`` channels. The rest stay as content.

    ``q`` and ``k`` are ``[..., heads, head_dim]``. On the real model
    ``rotary_dim`` is 64 of a 256-d head, and those 64 channels are split into
    mRoPE time/height/width. For text, all three position ids equal ``position``.
    """
    if rotary_dim % 2:
        raise ValueError("rotary_dim must be even")
    half = rotary_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(half, device=q.device, dtype=torch.float32) / half))
    angles = position * inv_freq
    cos = torch.cos(angles).to(q.dtype)
    sin = torch.sin(angles).to(q.dtype)

    def _rotate(t: torch.Tensor) -> torch.Tensor:
        left = t[..., :rotary_dim]
        rest = t[..., rotary_dim:]
        even = left[..., 0::2]
        odd = left[..., 1::2]
        rot_even = even * cos - odd * sin
        rot_odd = even * sin + odd * cos
        rotated = torch.stack((rot_even, rot_odd), dim=-1).reshape(*left.shape[:-1], rotary_dim)
        return torch.cat([rotated, rest], dim=-1)

    return _rotate(q), _rotate(k)


def gqa_token(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
) -> torch.Tensor:
    """Softmax attention for one query against a cache.

    ``q`` is ``[q_heads, head_dim]``. ``k_cache`` / ``v_cache`` are
    ``[kv_heads, tokens, head_dim]``. Query heads are grouped onto the fewer
    KV heads (24 onto 4 on the real model).
    """
    q_heads, head_dim = q.shape
    kv_heads, _tokens, _dim = k_cache.shape
    if q_heads % kv_heads:
        raise ValueError("q_heads must be divisible by kv_heads")
    group = q_heads // kv_heads
    qg = q.view(kv_heads, group, head_dim)
    scale = 1.0 / math.sqrt(head_dim)
    scores = torch.einsum("hgd,htd->hgt", qg.float(), k_cache.float()) * scale
    weights = torch.softmax(scores, dim=-1)
    out = torch.einsum("hgt,htd->hgd", weights, v_cache.float())
    return out.reshape(q_heads, head_dim).to(q.dtype)
