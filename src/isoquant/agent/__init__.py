"""Deterministic compression substrate: weight profiling + a validated rewrite menu.

The profiler turns each linear layer into cheap, interpretable measurements
(outliers, kurtosis, dynamic range, and the weight spectrum), and the menu exposes a
fixed set of deterministic tensor rewrites (keep, low-rank, prune, quantize) with
validated parameter schemas. Everything here is reproducible math — no LLM involved.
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
from isoquant.agent.profile import (
    RoleProfile,
    TensorProfile,
    aggregate_roles,
    per_tensor_profile,
    profile_model,
    tensor_spectrum,
)

__all__ = [
    "RoleProfile",
    "TensorProfile",
    "aggregate_roles",
    "profile_model",
    "tensor_spectrum",
    "per_tensor_profile",
    "MENU",
    "ParamSpec",
    "ToolSpec",
    "apply_recipe",
    "menu_schema",
    "validate_recipe",
    "weight_bytes",
]
