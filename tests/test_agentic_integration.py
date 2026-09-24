from __future__ import annotations

import os

import pytest
import torch.nn as nn

from isoquant.agent.planner import AgenticPlanner
from isoquant.agent.profile import aggregate_roles, profile_model
from isoquant.techniques.agentic_mixed_precision import AgenticMixedPrecision
from isoquant.techniques.quant_grid import IntLinear
from isoquant.types import EvalContext

pytestmark = pytest.mark.skipif(
    os.getenv("ISOQUANT_INTEGRATION") != "1",
    reason="set ISOQUANT_INTEGRATION=1 to hit your local llama-server agent",
)

BASE_URL = os.getenv("ISOQUANT_AGENT_BASE_URL", "http://127.0.0.1:8080")
MODEL = os.getenv("ISOQUANT_AGENT_MODEL", "Qwen 3.8 27B")


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear_attn = nn.Module()
        self.linear_attn.in_proj_a = nn.Linear(16, 8, bias=False)
        self.linear_attn.in_proj_z = nn.Linear(16, 8, bias=False)
        self.down_proj = nn.Linear(16, 16, bias=False)
        self.lm_head = nn.Linear(16, 8, bias=False)


def test_served_agent_plans_and_applies():
    model = _Block()
    roles = aggregate_roles(profile_model(model))
    planner = AgenticPlanner(base_url=BASE_URL, model=MODEL, max_repair_rounds=2)
    plan = planner.plan(roles, tensor_names={p.name for p in profile_model(model)})
    assert plan.source in {"agent", "fallback"}
    if plan.source == "agent":
        assert plan.policy.strip()

    out = AgenticMixedPrecision(agent_base_url=BASE_URL, agent_model=MODEL).apply(
        _Block(), EvalContext(device="cpu", seed=0)
    )
    assert isinstance(out.linear_attn.in_proj_a, IntLinear)
    assert out.down_proj.bits in {4, 8, 16}
