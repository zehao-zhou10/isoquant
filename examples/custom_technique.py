"""Apply hybrid_q4 to a tiny stand-in for one Qwen block.

The real candidate is the same pass on the BF16 GGUF, then a llama-server
score against Q4_K_M. This file does not download Qwen3.8-27B.

    python examples/custom_technique.py
"""

from __future__ import annotations

import torch
import torch.nn as nn

from isoquant.techniques.hybrid_q4 import HybridQ4
from isoquant.types import EvalContext


class TinyQwenBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear_attn = nn.Module()
        self.linear_attn.in_proj_a = nn.Linear(32, 4, bias=False)
        self.linear_attn.in_proj_qkv = nn.Linear(32, 32, bias=False)
        self.down_proj = nn.Linear(32, 32, bias=False)


def main() -> None:
    torch.manual_seed(0)
    block = TinyQwenBlock()
    with torch.no_grad():
        block.down_proj.weight.normal_(0, 0.02)
        block.down_proj.weight[:, 0] = 5
    HybridQ4(incoherence="channel", channel_alpha=0.5).apply(
        block,
        EvalContext(device="cpu", seed=0),
    )
    print("decay projection bits:", block.linear_attn.in_proj_a.bits)
    print("qkv projection bits:", block.linear_attn.in_proj_qkv.bits)
    print("ffn channel 0 scale:", float(block.down_proj.channel_scale[0]))
    x = torch.randn(1, 32)
    print("logits shape:", tuple(block.down_proj(block.linear_attn.in_proj_qkv(x)).shape))


if __name__ == "__main__":
    main()
