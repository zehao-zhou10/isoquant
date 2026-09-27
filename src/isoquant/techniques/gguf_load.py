from __future__ import annotations

import torch
import torch.nn as nn

from isoquant.registry import register
from isoquant.techniques.base import Technique
from isoquant.types import EvalContext

# GGUF per-block tensor suffix -> HF/transformers param suffix (relative to `model.layers.{i}.`).
# Confirmed against the Qwen3.5-0.8B GGUF (18 gated-delta-net blocks + 6 full-attention blocks).
_SUFFIX_TO_HF = {
    # shared by every block
    "attn_norm.weight": "input_layernorm.weight",
    "post_attention_norm.weight": "post_attention_layernorm.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
    # gated delta-net (linear attention)
    "attn_qkv.weight": "linear_attn.in_proj_qkv.weight",
    "attn_gate.weight": "linear_attn.in_proj_z.weight",
    "ssm_a": "linear_attn.A_log",
    "ssm_alpha.weight": "linear_attn.in_proj_a.weight",
    "ssm_beta.weight": "linear_attn.in_proj_b.weight",
    "ssm_conv1d.weight": "linear_attn.conv1d.weight",
    "ssm_dt.bias": "linear_attn.dt_bias",
    "ssm_norm.weight": "linear_attn.norm.weight",
    "ssm_out.weight": "linear_attn.out_proj.weight",
    # full attention
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
}


# GGUF logical suffixes whose value must be shifted by -1.0 before loading. llama.cpp stores every
# RMSNorm gamma as (gamma + 1); the HF Qwen3.5 module stores the raw gamma. (ssm_norm is NOT one of
# these — it is stored as the raw gamma and loads directly.)
_NORM_MINUS_ONE = {
    "attn_norm.weight",
    "post_attention_norm.weight",
    "attn_q_norm.weight",
    "attn_k_norm.weight",
    "output_norm.weight",
}


def _logical_suffix(gguf_name: str) -> str:
    """Strip the `blk.{i}.` prefix so global tensors (token_embd, output_norm) match by name."""
    parts = gguf_name.split(".")
    if parts[0] == "blk" and len(parts) >= 3:
        return ".".join(parts[2:])
    return gguf_name


def _gguf_to_hf(gguf_name: str) -> list[str]:
    """Map a GGUF tensor name to the HF param name(s) it fills.

    `token_embd` is tied in the GGUF (no separate output head), so it fills both the embedding
    and `lm_head`.
    """
    if gguf_name == "token_embd.weight":
        return ["model.embed_tokens.weight", "lm_head.weight"]
    if gguf_name == "output_norm.weight":
        return ["model.norm.weight"]
    parts = gguf_name.split(".")
    if parts[0] == "blk" and len(parts) >= 3:
        layer = parts[1]
        suffix = ".".join(parts[2:])
        if suffix not in _SUFFIX_TO_HF:
            raise KeyError(f"unknown GGUF tensor '{gguf_name}'")
        return [f"model.layers.{layer}.{_SUFFIX_TO_HF[suffix]}"]
    raise KeyError(f"unknown GGUF tensor '{gguf_name}'")


def load_gguf_weights(model: nn.Module, path: str) -> nn.Module:
    """Dequantize every tensor in the GGUF at ``path`` and copy it into ``model`` in place.

    The GGUF is read once (on CPU), each tensor is dequantized to its logical float shape, and the
    result is written into the matching model parameter (cast to the parameter's dtype, which is
    where the model already sits — on the GPU). This is a one-time weight load, not inference.
    """
    import numpy as np
    from gguf import GGUFReader, dequantize

    reader = GGUFReader(path)
    sd = model.state_dict()
    new: dict[str, torch.Tensor] = {}
    for t in reader.tensors:
        arr = dequantize(np.array(t.data), t.tensor_type)  # float32, already in HF [out, in] order
        suffix = _logical_suffix(t.name)
        if suffix == "ssm_a":
            # Gated delta-net decay: llama.cpp stores A = -exp(A_log); HF stores A_log.
            # Invert to the HF parametrization: A_log = log(-A).
            arr = np.log(-np.asarray(arr, dtype=np.float64)).astype(np.float32)
        elif suffix in _NORM_MINUS_ONE:
            # llama.cpp stores the RMSNorm gamma as (gamma + 1); HF stores the raw gamma.
            arr = arr - 1.0
        for hf in _gguf_to_hf(t.name):
            if hf not in sd:
                continue
            target = sd[hf]
            if tuple(arr.shape) != tuple(target.shape):
                arr = np.ascontiguousarray(arr).reshape(tuple(target.shape))
            new[hf] = torch.from_numpy(arr).to(dtype=target.dtype)
    missing = [k for k in sd if k not in new]
    if missing:
        raise RuntimeError(f"GGUF left {len(missing)} HF params unfilled, e.g. {missing[:8]}")
    extra = [k for k in new if k not in sd]
    if extra:
        raise RuntimeError(f"GGUF produced {len(extra)} unexpected params, e.g. {extra[:8]}")
    model.load_state_dict(new)
    return model


@register("technique")
class GgufLoad(Technique):
    """Load an official GGUF (dequantized) as the real frontier reference.

    The weights are dequantized once and copied into the model, so the reference is then scored by
    the exact same in-process GPU eval (WikiText-2 ppl + likelihood-MMLU) as every compressed
    candidate. ``path`` is the GGUF on disk; its byte size is the deployable footprint reported
    for the candidate.
    """

    name = "gguf_load"
    kind = "compressive"
    terminal = True

    def __init__(self, path: str) -> None:
        super().__init__(path=path)
        self.path = path

    def apply(self, model: nn.Module, ctx: EvalContext) -> nn.Module:
        model = model.eval()
        load_gguf_weights(model, self.path)
        return model
