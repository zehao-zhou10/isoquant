from __future__ import annotations

import json

import torch.nn as nn

from isoquant.agent.planner import (
    _extract_json,
    _validate,
    AgenticPlanner,
    CompressionPlan,
    TensorDecision,
    resolve_plan,
)
from isoquant.agent.profile import RoleProfile, TensorProfile, profile_model


def _roles() -> list[RoleProfile]:
    return [
        RoleProfile(
            role="recurrence",
            n_tensors=2,
            n_params=100,
            mean_outlier_ratio=0.08,
            max_outlier_ratio=0.2,
            mean_kurtosis=9.0,
            mean_dynamic_range=120.0,
            mean_row_cv=0.4,
            top_tensors=[{"name": "rec.a", "score": 0.9, "outlier_ratio": 0.2}],
        ),
        RoleProfile(
            role="ffn",
            n_tensors=3,
            n_params=900,
            mean_outlier_ratio=0.02,
            max_outlier_ratio=0.05,
            mean_kurtosis=1.0,
            mean_dynamic_range=12.0,
            mean_row_cv=0.1,
            top_tensors=[{"name": "ffn.down", "score": 0.2, "outlier_ratio": 0.05}],
        ),
    ]


def _profiles() -> list[TensorProfile]:
    return [
        TensorProfile("rec.a", "recurrence", 16, 8, 100, 0.2, 200.0, 20.0, 0.5, 0.9),
        TensorProfile("ffn.down", "ffn", 16, 16, 900, 0.05, 12.0, 1.0, 0.1, 0.2),
    ]


def test_extract_json_strips_fences_and_prose():
    raw = 'Sure! Here it is:\n```json\n{"default_bits": 4}\n```\nDone.'
    assert _extract_json(raw) == {"default_bits": 4}
    assert _extract_json("no json here") is None


def test_validate_accepts_known_roles_and_bits():
    errors = _validate(
        {"default_bits": 4, "role_bits": {"recurrence": 8, "ffn": 4}, "overrides": []},
        known_roles={"recurrence", "ffn"},
        known_tensors={"rec.a", "ffn.down"},
    )
    assert errors == []


def test_validate_rejects_unknown_role_and_bad_bits():
    errors = _validate(
        {"role_bits": {"mystery": 8}, "overrides": [{"tensor": "rec.a", "bits": 7}]},
        known_roles={"recurrence"},
        known_tensors={"rec.a"},
    )
    assert any("unknown role" in e for e in errors)
    assert any("bits 7" in e or "bits" in e for e in errors)


def test_plan_accepts_a_valid_agent_policy():
    planner = AgenticPlanner(
        transport=lambda prompt, mt, temp: json.dumps(
            {
                "policy": "protect recurrence, int4 ffn",
                "default_bits": 4,
                "role_bits": {"recurrence": 8, "ffn": 4},
                "overrides": [],
            }
        )
    )
    plan = planner.plan(_roles(), tensor_names={"rec.a", "ffn.down"})
    assert plan.source == "agent"
    assert plan.n_repair_rounds == 0
    assert plan.role_bits == {"recurrence": 8, "ffn": 4}
    assert plan.bits_for("rec.a", "recurrence") == 8
    assert plan.bits_for("ffn.down", "ffn") == 4


def test_plan_repairs_invalid_then_valid():
    responses = iter(
        [
            "not json at all",
            json.dumps(
                {
                    "policy": "ok",
                    "default_bits": 4,
                    "role_bits": {"recurrence": 8, "ffn": 4},
                    "overrides": [],
                }
            ),
        ]
    )
    planner = AgenticPlanner(transport=lambda p, mt, t: next(responses), max_repair_rounds=2)
    plan = planner.plan(_roles(), tensor_names={"rec.a", "ffn.down"})
    assert plan.source == "agent"
    assert plan.n_repair_rounds == 1
    assert len(plan.transcript) == 2


def test_plan_falls_back_when_agent_is_down():
    def boom(prompt, mt, temp):
        raise ConnectionError("llama-server unavailable")

    planner = AgenticPlanner(transport=boom)
    plan = planner.plan(_roles())
    assert plan.source == "fallback"
    assert "agent unavailable" in plan.note
    assert plan.role_bits.get("recurrence") == 8


def test_plan_falls_back_when_agent_keeps_failing():
    planner = AgenticPlanner(transport=lambda p, mt, t: "nope", max_repair_rounds=1)
    plan = planner.plan(_roles())
    assert plan.source == "fallback"
    assert plan.n_repair_rounds == 0


def test_resolve_plan_clamps_int8_to_budget():
    profiles = _profiles()
    plan = CompressionPlan(
        default_bits=8,
        role_bits={"recurrence": 8, "ffn": 8},
    )
    name_to_bits = resolve_plan(plan, profiles, int8_budget_frac=0.10)
    total = sum(p.n_params for p in profiles)
    int8 = sum(p.n_params for p in profiles if name_to_bits[p.name] == 8)
    assert int8 <= 0.10 * total
    assert name_to_bits["ffn.down"] == 4
    assert name_to_bits["rec.a"] == 8


def test_bits_for_prefers_override_over_role():
    plan = CompressionPlan(
        default_bits=4,
        role_bits={"ffn": 4},
        overrides=[TensorDecision("ffn.down", 16, "keep full")],
    )
    assert plan.bits_for("ffn.down", "ffn") == 16
    assert plan.bits_for("other", "ffn") == 4


def test_profile_model_feeds_resolve_end_to_end():
    class _Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.in_proj_a = nn.Linear(16, 8, bias=False)
            self.down_proj = nn.Linear(16, 16, bias=False)

    model = _Block()
    profiles = profile_model(model)
    plan = CompressionPlan(default_bits=4, role_bits={"recurrence": 8, "ffn": 4})
    name_to_bits = resolve_plan(plan, profiles, int8_budget_frac=0.5)
    assert name_to_bits["in_proj_a"] == 8
    assert name_to_bits["down_proj"] == 4
