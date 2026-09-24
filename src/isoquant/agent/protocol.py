"""Render the confining protocol payload and parse the agent's action choices.

This is "the work before the agent works": a fixed, structured description of the
objective, the per-tensor measurement, and the exact menu of deterministic tools
(with parameter schemas) the agent may choose. The agent replies with a list of
actions over that menu; ``parse_actions`` extracts and validates the shape, and
``apply_recipe`` (in ``menu``) executes it deterministically.
"""

from __future__ import annotations

import json
from typing import Any

from isoquant.agent.menu import MENU
from isoquant.agent.planner import _extract_json

_OUTPUT_SCHEMA = {
    "type": "object",
    "required": ["actions"],
    "properties": {
        "actions": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "required": ["op"],
                "properties": {
                    "op": {"type": "string", "enum": list(MENU)},
                    "params": {"type": "object"},
                    "rationale": {"type": "string"},
                },
            },
        },
        "rationale": {"type": "string"},
    },
}

_RULES = (
    "Pick only tools from 'tools' and only parameters listed in each tool's schema.",
    "A terminal tool (quantize / lowrank_residual) must be the last action.",
    "Prefer the smallest action set that meets the objective.",
    "Use 'keep' if the tensor should stay at full precision.",
)


def render_protocol(
    measurement: dict[str, Any],
    objective: dict[str, Any] | None = None,
    budget: dict[str, Any] | None = None,
) -> str:
    """Compact JSON protocol: objective + measurement + tool menu + output schema."""
    payload = {
        "task": "rewrite this tensor to lower substrate at acceptable quality",
        "objective": objective or {"direction": "minimize size", "quality": "within budget"},
        "budget": budget or {},
        "measurement": measurement,
        "tools": [tool.schema() for tool in MENU.values()],
        "output_schema": _OUTPUT_SCHEMA,
        "rules": _RULES,
    }
    return json.dumps(payload, separators=(",", ":"), sort_keys=False)


def parse_actions(text: str) -> list[dict[str, Any]]:
    """Extract the agent's action list from its raw reply.

    Accepts ``{"actions": [...]}`` (the documented form) or a single action object.
    """
    payload = _extract_json(text)
    if payload is None:
        raise ValueError("agent response contained no JSON object")
    if "op" in payload and "actions" not in payload:
        return [payload]
    actions = payload.get("actions") or payload.get("tools") or []
    if not isinstance(actions, list) or not actions:
        raise ValueError("agent must return a non-empty 'actions' list")
    return actions
