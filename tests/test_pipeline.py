from __future__ import annotations

import torch
import torch.nn as nn

from isoquant.registry import instantiate_technique
from isoquant.techniques.pipeline import Pipeline
from isoquant.techniques.quant_grid import IntLinear
from isoquant.types import EvalContext


def _ctx() -> EvalContext:
    return EvalContext(device="cpu", seed=0)


def _block() -> nn.Module:
    torch.manual_seed(0)
    model = nn.Module()
    model.down_proj = nn.Linear(64, 32, bias=False)
    with torch.no_grad():
        core = torch.randn(32, 8) @ torch.randn(8, 64)
        model.down_proj.weight.copy_(core + 0.01 * torch.randn(32, 64))
    return model


def _denoise_hybrid() -> dict:
    return {
        "name": "pipeline",
        "label": "denoise_hybrid",
        "steps": [
            {"name": "lowrank_denoise", "energy": 0.999},
            {"name": "hybrid_q4", "incoherence": "hadamard", "hadamard_block": 32},
        ],
    }


def test_pipeline_applies_steps_in_order():
    step = instantiate_technique(_denoise_hybrid())
    out = step.apply(_block(), _ctx())
    # The terminal quantizer ran last, so the Linear is now an IntLinear.
    assert isinstance(out.down_proj, IntLinear)
    # The denoiser ran first and reported on the original Linear.
    denoise = step.steps[0]
    assert denoise.report[0]["name"] == "down_proj"
    assert denoise.report[0]["kept_rank"] <= denoise.report[0]["total_rank"]
    assert [r["name"] for r in step.step_reports] == ["lowrank_denoise", "hybrid_q4"]


def test_pipeline_single_step_equals_bare_technique():
    via_pipeline = instantiate_technique(
        {"name": "pipeline", "label": "solo", "steps": [{"name": "lowrank_denoise", "energy": 0.99}]}
    )
    bare = instantiate_technique({"name": "lowrank_denoise", "energy": 0.99})
    model_p = via_pipeline.apply(_block(), _ctx())
    bare.apply(_block(), _ctx())
    assert isinstance(model_p.down_proj, nn.Linear)
    assert via_pipeline.steps[0].report[0]["kept_rank"] == bare.report[0]["kept_rank"]


def test_pipeline_rejects_weight_edit_after_quantizer():
    try:
        instantiate_technique(
            {
                "name": "pipeline",
                "label": "bad",
                "steps": [
                    {"name": "hybrid_q4", "incoherence": "none"},
                    {"name": "lowrank_denoise", "energy": 0.999},
                ],
            }
        )
    except ValueError as exc:
        assert "terminal" in str(exc)
    else:
        raise AssertionError("expected pipeline to reject a step after a terminal step")


def test_pipeline_allows_identity_after_terminal():
    step = instantiate_technique(
        {
            "name": "pipeline",
            "label": "ok",
            "steps": [
                {"name": "hybrid_q4", "incoherence": "hadamard", "hadamard_block": 32},
                {"name": "identity"},
            ],
        }
    )
    out = step.apply(_block(), _ctx())
    assert isinstance(out.down_proj, IntLinear)


def test_pipeline_flattens_nested_steps():
    step = instantiate_technique(
        {
            "name": "pipeline",
            "label": "nested",
            "steps": [
                {"name": "lowrank_denoise", "energy": 0.999},
                {
                    "name": "pipeline",
                    "steps": [{"name": "hybrid_q4", "incoherence": "hadamard", "hadamard_block": 32}],
                },
            ],
        }
    )
    # Nested pipeline is flattened to two linear steps, and the terminal one is last.
    assert [s.name for s in step.steps] == ["lowrank_denoise", "hybrid_q4"]
    out = step.apply(_block(), _ctx())
    assert isinstance(out.down_proj, IntLinear)


def test_pipeline_label_sets_name():
    step = instantiate_technique(_denoise_hybrid())
    assert step.name == "denoise_hybrid"


def test_pipeline_empty_raises():
    try:
        Pipeline(steps=[])
    except ValueError as exc:
        assert "at least one step" in str(exc)
    else:
        raise AssertionError("expected an empty pipeline to raise")


def test_pipeline_step_failure_is_attributed():
    step = instantiate_technique(
        {
            "name": "pipeline",
            "label": "failing",
            "steps": [
                {"name": "lowrank_denoise", "energy": 0.999, "scope": "down_proj"},
                {"name": "lowrank_denoise", "energy": 0.999, "scope": "does_not_exist"},
            ],
        }
    )
    try:
        step.apply(_block(), _ctx())
    except RuntimeError as exc:
        assert "step 1" in str(exc) and "lowrank_denoise" in str(exc)
    else:
        raise AssertionError("expected the failing pipeline step to raise")
