"""Agentic compression: a served LLM plans mixed precision from a weight profile.

The served model (e.g. ``Qwen 3.8 27B`` on llama-server) is the *decision* agent. It
reasons over cheap per-role weight measurements (outliers, kurtosis, dynamic range) and
emits a validated, budget-clamped mixed-precision policy that a ``Technique`` then applies.
"""

from isoquant.agent.menu import (
    MENU,
    ParamSpec,
    ToolSpec,
    apply_recipe,
    menu_schema,
    validate_recipe,
    weight_bytes,
)
from isoquant.agent.planner import (
    AgenticPlanner,
    CompressionPlan,
    TensorDecision,
    plan_stats,
    resolve_plan,
)
from isoquant.agent.profile import (
    RoleProfile,
    TensorProfile,
    aggregate_roles,
    per_tensor_profile,
    profile_model,
    tensor_spectrum,
)
from isoquant.agent.protocol import parse_actions, render_protocol

__all__ = [
    "AgenticPlanner",
    "CompressionPlan",
    "TensorDecision",
    "RoleProfile",
    "TensorProfile",
    "aggregate_roles",
    "profile_model",
    "tensor_spectrum",
    "per_tensor_profile",
    "plan_stats",
    "resolve_plan",
    "MENU",
    "ParamSpec",
    "ToolSpec",
    "apply_recipe",
    "menu_schema",
    "validate_recipe",
    "weight_bytes",
    "parse_actions",
    "render_protocol",
]
