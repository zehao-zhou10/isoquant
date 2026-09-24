"""Run agentic mixed precision on a tiny Qwen stand-in, with a mock agent.

This does not download Qwen3.8-27B and does not hit llama-server. It wires the same
planner + technique the real run uses, with a scripted "agent" that returns a JSON
policy, so you can see the prompt, the decision, and the resulting bit-widths.

    python examples/agentic_compression.py
"""

from __future__ import annotations

import json

import torch
import torch.nn as nn

from isoquant.techniques.agentic_mixed_precision import AgenticMixedPrecision
from isoquant.types import EvalContext


class TinyQwenBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear_attn = nn.Module()
        self.linear_attn.in_proj_a = nn.Linear(32, 4, bias=False)
        self.linear_attn.in_proj_qkv = nn.Linear(32, 32, bias=False)
        self.linear_attn.in_proj_z = nn.Linear(32, 16, bias=False)
        self.down_proj = nn.Linear(32, 32, bias=False)
        self.lm_head = nn.Linear(32, 8, bias=False)


def _mock_agent(prompt: str, max_tokens: int, temperature: float) -> str:
    print("---- prompt sent to the agent (truncated) ----")
    print("\n".join(prompt.splitlines()[:14]) + "\n...")
    decision = {
        "policy": "int8 for recurrent state + logits + output gate, int4 for the SwiGLU bulk",
        "default_bits": 4,
        "role_bits": {"recurrence": 8, "lm_head": 8, "output_gate": 8, "ffn": 4, "gdn_proj": 4},
        "overrides": [],
    }
    print("---- agent response ----")
    print(json.dumps(decision, indent=2))
    return json.dumps(decision)


def main() -> None:
    torch.manual_seed(0)
    block = TinyQwenBlock()
    with torch.no_grad():
        block.down_proj.weight.normal_(0, 0.02)
        block.down_proj.weight[:, 0] = 5

    technique = AgenticMixedPrecision(
        agent_model="Qwen 3.8 27B (mock)",
        int8_budget_frac=0.6,
        transport=_mock_agent,
    )
    out = technique.apply(block, EvalContext(device="cpu", seed=0))

    print("---- resulting bit-widths ----")
    for name, module in out.named_modules():
        if name and hasattr(module, "bits"):
            print(f"  {name}: {module.bits}-bit")
    print("plan source:", technique.last_plan.source)
    print("int8 fraction:", round(technique.last_stats["int8_frac"], 3))


if __name__ == "__main__":
    main()
