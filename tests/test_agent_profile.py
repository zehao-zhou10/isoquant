from __future__ import annotations

import json

import torch
import torch.nn as nn

from isoquant.agent.profile import (
    aggregate_roles,
    prompt_payload,
    profile_model,
    sensitivity_score,
)
from isoquant.qwen38 import classify_tensor


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear_attn = nn.Module()
        self.linear_attn.in_proj_a = nn.Linear(16, 8, bias=False)
        self.linear_attn.in_proj_qkv = nn.Linear(16, 16, bias=False)
        self.down_proj = nn.Linear(16, 16, bias=False)
        self.lm_head = nn.Linear(16, 8, bias=False)


def test_profile_covers_every_linear_with_finite_stats():
    model = _Block()
    profiles = profile_model(model)
    names = {p.name for p in profiles}
    assert names == {
        "linear_attn.in_proj_a",
        "linear_attn.in_proj_qkv",
        "down_proj",
        "lm_head",
    }
    for profile in profiles:
        assert profile.role == classify_tensor(profile.name)
        assert profile.n_params > 0
        assert 0.0 <= profile.score <= 1.0
        assert 0.0 <= profile.outlier_ratio <= 1.0
        assert profile.dynamic_range >= 1.0


def test_spike_is_ranked_more_sensitive_than_uniform():
    model = _Block()
    with torch.no_grad():
        model.down_proj.weight.copy_(0.01 * torch.randn_like(model.down_proj.weight))
        model.down_proj.weight[:, 0] = 50.0
        model.linear_attn.in_proj_qkv.weight.copy_(0.01 * torch.randn_like(
            model.linear_attn.in_proj_qkv.weight
        ))
    by_name = {p.name: p for p in profile_model(model)}
    assert by_name["down_proj"].score > by_name["linear_attn.in_proj_qkv"].score
    assert by_name["down_proj"].outlier_ratio > by_name["linear_attn.in_proj_qkv"].outlier_ratio


def test_sensitivity_score_is_bounded_and_monotonic_in_outliers():
    low = sensitivity_score(0.0, 1.0, 0.0, 0.0)
    high = sensitivity_score(0.5, 1.0, 0.0, 0.0)
    assert 0.0 <= low <= 1.0
    assert high > low


def test_aggregate_roles_groups_and_orders_by_size():
    model = _Block()
    roles = aggregate_roles(profile_model(model), top_k=1)
    by_role = {r.role: r for r in roles}
    assert set(by_role) == {"recurrence", "gdn_proj", "ffn", "lm_head"}
    assert by_role["recurrence"].n_tensors == 1
    assert by_role["recurrence"].top_tensors
    assert all(len(r.top_tensors) <= 1 for r in roles)
    sizes = [r.n_params for r in roles]
    assert sizes == sorted(sizes, reverse=True)


def test_prompt_payload_is_compact_valid_json():
    model = _Block()
    payload = json.loads(prompt_payload(aggregate_roles(profile_model(model))))
    assert isinstance(payload, list)
    assert all("role" in row and "n_tensors" in row for row in payload)
    assert len(prompt_payload(aggregate_roles(profile_model(model)))) < 2000
