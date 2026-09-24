from __future__ import annotations

import json

import torch.nn as nn

from isoquant.techniques.agentic_mixed_precision import AgenticMixedPrecision
from isoquant.techniques.quant_grid import IntLinear
from isoquant.types import EvalContext


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear_attn = nn.Module()
        self.linear_attn.in_proj_a = nn.Linear(16, 8, bias=False)
        self.linear_attn.in_proj_z = nn.Linear(16, 8, bias=False)
        self.down_proj = nn.Linear(16, 16, bias=False)
        self.lm_head = nn.Linear(16, 8, bias=False)


def _ctx() -> EvalContext:
    return EvalContext(device="cpu", seed=0)


def _policy(roles: dict[str, int], overrides: list[dict] | None = None) -> str:
    return json.dumps(
        {
            "policy": "test policy",
            "default_bits": 4,
            "role_bits": roles,
            "overrides": overrides or [],
        }
    )


def test_agent_policy_assigns_bits_by_role():
    transport = lambda p, mt, t: _policy({"recurrence": 8, "output_gate": 8, "ffn": 4, "lm_head": 8})
    out = AgenticMixedPrecision(agent_model="mock", int8_budget_frac=0.6, transport=transport).apply(_Block(), _ctx())
    assert isinstance(out.linear_attn.in_proj_a, IntLinear)
    assert out.linear_attn.in_proj_a.bits == 8
    assert out.linear_attn.in_proj_z.bits == 8
    assert out.down_proj.bits == 4
    assert out.lm_head.bits == 8


def test_agent_override_beats_role():
    transport = lambda p, mt, t: _policy(
        {"recurrence": 8, "ffn": 4},
        overrides=[{"tensor": "down_proj", "bits": 8, "rationale": "sensitive ffn"}],
    )
    out = AgenticMixedPrecision(agent_model="mock", int8_budget_frac=0.5, transport=transport).apply(
        _Block(), _ctx()
    )
    assert out.down_proj.bits == 8


def test_protect_output_gate_overrides_agent():
    transport = lambda p, mt, t: _policy({"recurrence": 8, "output_gate": 4, "ffn": 4, "lm_head": 8})
    out = AgenticMixedPrecision(
        agent_model="mock",
        int8_budget_frac=0.6,
        protect_output_gate=True,
        transport=transport,
    ).apply(_Block(), _ctx())
    assert out.linear_attn.in_proj_z.bits == 8


def test_full_precision_keep_is_left_alone():
    transport = lambda p, mt, t: _policy({"recurrence": 8, "ffn": 4, "lm_head": 16})
    out = AgenticMixedPrecision(agent_model="mock", int8_budget_frac=0.6, transport=transport).apply(
        _Block(), _ctx()
    )
    assert isinstance(out.lm_head, nn.Linear)
    assert not isinstance(out.lm_head, IntLinear)
    assert out.down_proj.bits == 4


def test_fallback_when_no_agent_configured():
    out = AgenticMixedPrecision(int8_budget_frac=0.5).apply(_Block(), _ctx())
    assert out.linear_attn.in_proj_a.bits == 8
    assert out.down_proj.bits == 4
    assert out.lm_head.bits == 8


def test_plan_path_is_used_without_transport(tmp_path):
    plan_file = tmp_path / "plan.json"
    plan_file.write_text(
        json.dumps(
            {
                "policy": "from file",
                "default_bits": 4,
                "role_bits": {"recurrence": 8, "ffn": 4, "lm_head": 8, "output_gate": 8},
                "overrides": [],
            }
        ),
        encoding="utf-8",
    )
    out = AgenticMixedPrecision(plan_path=str(plan_file), int8_budget_frac=0.6).apply(_Block(), _ctx())
    assert out.linear_attn.in_proj_z.bits == 8
    assert out.down_proj.bits == 4


def test_describe_exposes_plan_stats_and_session():
    transport = lambda p, mt, t: _policy({"recurrence": 8, "ffn": 4, "lm_head": 8, "output_gate": 8})
    tech = AgenticMixedPrecision(agent_model="mock", transport=transport)
    tech.apply(_Block(), _ctx())
    data = tech.describe()
    assert data["plan"]["source"] == "agent"
    assert data["plan"]["policy"] == "test policy"
    assert "params_by_bits" in data["stats"]
    assert data["session"]["transcript"]
    assert json.dumps(data)  # fully serializable
