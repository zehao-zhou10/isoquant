from __future__ import annotations

import json

import pytest
import torch
import torch.nn as nn

from isoquant.agent.menu import MENU, apply_recipe, validate_recipe, weight_bytes
from isoquant.agent.profile import per_tensor_profile, tensor_spectrum
from isoquant.agent.protocol import parse_actions, render_protocol
from isoquant.qwen38 import classify_tensor
from isoquant.techniques.quant_grid import IntLinear
from isoquant.techniques.quantize_lowrank import LowRankLinear


def test_menu_is_self_describing_and_complete():
    assert set(MENU) == {"keep", "lowrank", "prune", "quantize", "lowrank_residual"}
    for tool in MENU.values():
        schema = tool.schema()
        assert schema["name"] == tool.name
        assert schema["description"]
        assert isinstance(schema["terminal"], bool)
        for param in schema["params"]:
            assert param["name"]
            assert param["type"] in ("int", "float", "str")
            assert param["description"]
    assert MENU["quantize"].terminal is True
    assert MENU["lowrank_residual"].terminal is True
    assert MENU["keep"].terminal is False
    assert MENU["lowrank"].terminal is False
    assert MENU["prune"].terminal is False


def test_param_validation_rejects_bad_values():
    assert MENU["quantize"].resolve({"bits": 4})["bits"] == 4
    assert MENU["prune"].resolve({})["amount"] == 0.5
    with pytest.raises(ValueError, match="not in"):
        MENU["quantize"].resolve({"bits": 5})
    with pytest.raises(ValueError, match="requires param"):
        MENU["lowrank"].resolve({})
    with pytest.raises(ValueError, match="below minimum"):
        MENU["lowrank"].resolve({"rank": 0})
    with pytest.raises(ValueError, match="unknown params"):
        MENU["quantize"].resolve({"bits": 4, "bogus": 1})


def test_terminal_tool_must_be_last():
    with pytest.raises(ValueError, match="terminal tool"):
        validate_recipe(
            [
                {"op": "quantize", "params": {"bits": 4}},
                {"op": "lowrank", "params": {"rank": 2}},
            ]
        )
    resolved = validate_recipe(
        [
            {"op": "lowrank", "params": {"rank": 2}},
            {"op": "quantize", "params": {"bits": 4}},
        ]
    )
    assert [t.name for t, _ in resolved] == ["lowrank", "quantize"]


def test_unknown_tool_and_empty_recipe_rejected():
    with pytest.raises(ValueError, match="unknown tool"):
        validate_recipe([{"op": "explode"}])
    with pytest.raises(ValueError, match="at least one"):
        validate_recipe([])


def test_quantize_reduces_substrate():
    module = nn.Linear(16, 16, bias=False)
    before = weight_bytes(module)
    result, reports = apply_recipe(module, [{"op": "quantize", "params": {"bits": 4}}])
    assert isinstance(result, IntLinear)
    assert result is not module
    assert reports[-1]["weight_bytes"] < before


def test_lowrank_residual_reduces_substrate():
    module = nn.Linear(16, 16, bias=False)
    before = weight_bytes(module)
    result, _ = apply_recipe(module, [{"op": "lowrank_residual", "params": {"rank": 4}}])
    assert isinstance(result, LowRankLinear)
    assert weight_bytes(result) < before


def test_recipe_composes_denoise_then_quantize():
    result, reports = apply_recipe(
        nn.Linear(32, 32, bias=False),
        [
            {"op": "lowrank", "params": {"rank": 8}},
            {"op": "quantize", "params": {"bits": 8, "incoherence": "hadamard", "hadamard_block": 8}},
        ],
    )
    assert isinstance(result, IntLinear)
    assert [r["op"] for r in reports] == ["lowrank", "quantize"]


def test_keep_is_a_noop():
    module = nn.Linear(16, 16, bias=False)
    before = weight_bytes(module)
    result, reports = apply_recipe(module, [{"op": "keep"}])
    assert result is module
    assert reports[0]["weight_bytes"] == before


def test_spectrum_is_deterministic_and_discriminates_rank():
    full = torch.randn(64, 64)
    low_rank = torch.randn(64, 4) @ torch.randn(4, 64)
    full_stats = tensor_spectrum(full)
    assert full_stats == tensor_spectrum(full)
    assert 0.0 <= full_stats["energy"] <= 1.0
    assert full_stats["condition_number"] >= 1.0
    assert full_stats["effective_rank"] >= 1.0
    low_stats = tensor_spectrum(low_rank)
    assert low_stats["energy"] > full_stats["energy"]
    assert low_stats["energy"] > 0.99
    assert full_stats["energy"] < 0.99


def test_per_tensor_profile_covers_stats_and_spectrum():
    profile = per_tensor_profile(nn.Linear(16, 8, bias=False), "down_proj")
    for key in ("name", "role", "n_params", "outlier_ratio", "score", "spectrum"):
        assert key in profile
    assert profile["role"] == classify_tensor("down_proj")
    assert set(profile["spectrum"]) == {"energy", "spectral_gap", "condition_number", "effective_rank"}


def test_render_protocol_is_compact_valid_json():
    measurement = per_tensor_profile(nn.Linear(16, 8, bias=False), "down_proj")
    payload = json.loads(render_protocol(measurement))
    assert {tool["name"] for tool in payload["tools"]} == set(MENU)
    assert payload["measurement"]["name"] == "down_proj"
    assert "actions" in payload["output_schema"]["properties"]
    assert payload["rules"]
    assert len(render_protocol(measurement)) < 4000


def test_parse_actions_accepts_documented_forms_and_rejects_garbage():
    two = parse_actions(
        '{"actions":[{"op":"lowrank","params":{"rank":4}},{"op":"quantize","params":{"bits":8}}]}'
    )
    assert [a["op"] for a in two] == ["lowrank", "quantize"]
    single = parse_actions('{"op":"quantize","params":{"bits":4}}')
    assert single == [{"op": "quantize", "params": {"bits": 4}}]
    with pytest.raises(ValueError, match="no JSON object"):
        parse_actions("no structured reply here")
