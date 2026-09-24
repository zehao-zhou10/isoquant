"""Deterministic rewrite "menu": the tensor operations an agent may select.

The agent never rederives compression math. It picks a tool and a parameter
binding from this fixed, validated menu; the menu then executes the rewrite with
the same tested primitives the standalone techniques use (``quantize_linear``,
``_quantize_linear``, L1 pruning, SVD truncation). A tool is ``terminal`` when it
replaces the ``nn.Linear`` module (quantize / low-rank-residual); a terminal tool
must be the last action in a tensor's recipe.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune

from isoquant.techniques.quant_grid import quantize_linear
from isoquant.techniques.quantize_lowrank import _quantize_linear as _lowrank_residual_module


@dataclass(frozen=True)
class ParamSpec:
    """One tunable parameter of a menu tool, with a validated range."""

    name: str
    kind: str  # "int" | "float" | "str"
    description: str
    default: Any = None
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[Any, ...] = ()

    def validate(self, value: Any) -> Any:
        if self.kind == "int":
            value = int(value)
        elif self.kind == "float":
            value = float(value)
        if self.choices:
            if value not in self.choices:
                raise ValueError(f"param {self.name}={value!r} not in {self.choices}")
            return value
        if self.kind in ("int", "float"):
            if self.minimum is not None and value < self.minimum:
                raise ValueError(f"param {self.name}={value} below minimum {self.minimum}")
            if self.maximum is not None and value > self.maximum:
                raise ValueError(f"param {self.name}={value} above maximum {self.maximum}")
        return value

    def schema(self) -> dict[str, Any]:
        spec: dict[str, Any] = {"name": self.name, "type": self.kind, "description": self.description}
        if self.default is not None:
            spec["default"] = self.default
        if self.choices:
            spec["choices"] = list(self.choices)
        if self.kind in ("int", "float"):
            if self.minimum is not None:
                spec["minimum"] = self.minimum
            if self.maximum is not None:
                spec["maximum"] = self.maximum
        return spec


@dataclass(frozen=True)
class ToolSpec:
    """A deterministic tensor rewrite: a validated parameter set plus an applier."""

    name: str
    description: str
    apply: Callable[[nn.Linear, dict[str, Any]], nn.Module]
    terminal: bool = False
    params: tuple[ParamSpec, ...] = ()

    def schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "terminal": self.terminal,
            "params": [p.schema() for p in self.params],
        }

    def resolve(self, params: dict[str, Any]) -> dict[str, Any]:
        known = {p.name for p in self.params}
        unknown = set(params) - known
        if unknown:
            raise ValueError(f"tool {self.name} got unknown params {sorted(unknown)}")
        resolved: dict[str, Any] = {}
        for spec in self.params:
            value = params.get(spec.name, spec.default)
            if value is None and spec.default is None:
                raise ValueError(f"tool {self.name} requires param {spec.name}")
            resolved[spec.name] = spec.validate(value)
        return resolved


def _keep(linear: nn.Linear, params: dict[str, Any]) -> nn.Linear:
    del params
    return linear


def _lowrank(linear: nn.Linear, params: dict[str, Any]) -> nn.Linear:
    rank = int(params["rank"])
    weight = linear.weight.detach().float()
    out_features, in_features = weight.shape
    rank = max(1, min(rank, in_features, out_features))
    u, s, vh = torch.linalg.svd(weight, full_matrices=False)
    with torch.no_grad():
        linear.weight.copy_((u[:, :rank] * s[:rank]) @ vh[:rank, :])
    return linear


def _quantize(linear: nn.Linear, params: dict[str, Any]) -> nn.Module:
    bits = int(params["bits"])
    incoherence = params["incoherence"]
    if incoherence == "hadamard":
        return quantize_linear(linear, bits, hadamard_block=int(params["hadamard_block"]))
    if incoherence == "channel":
        return quantize_linear(linear, bits, channel_alpha=float(params["channel_alpha"]))
    return quantize_linear(linear, bits)


def _lowrank_residual(linear: nn.Linear, params: dict[str, Any]) -> nn.Module:
    return _lowrank_residual_module(linear, int(params["rank"]))


def _prune(linear: nn.Linear, params: dict[str, Any]) -> nn.Linear:
    amount = float(params["amount"])
    prune.l1_unstructured(linear, name="weight", amount=amount)
    prune.remove(linear, "weight")
    return linear


MENU: dict[str, ToolSpec] = {
    "keep": ToolSpec(
        name="keep",
        description="Leave the tensor at full precision (no rewrite).",
        apply=_keep,
    ),
    "lowrank": ToolSpec(
        name="lowrank",
        description=(
            "Denoise: truncate the weight to rank r. Keeps the module dense, so pair "
            "it before a terminal op to cut effective rank before quantization."
        ),
        apply=_lowrank,
        params=(ParamSpec("rank", "int", "kept rank", minimum=1),),
    ),
    "prune": ToolSpec(
        name="prune",
        description="Zero out the smallest-magnitude weights (L1 sparsity). Keeps the module dense.",
        apply=_prune,
        params=(ParamSpec("amount", "float", "fraction to prune", default=0.5, minimum=0.0, maximum=0.9),),
    ),
    "quantize": ToolSpec(
        name="quantize",
        description="Terminal: store on a per-row int grid (4 or 8 bits), optional incoherence transform.",
        apply=_quantize,
        terminal=True,
        params=(
            ParamSpec("bits", "int", "bit width", default=8, choices=(4, 8)),
            ParamSpec("incoherence", "str", "grid transform", default="none", choices=("none", "hadamard", "channel")),
            ParamSpec("hadamard_block", "int", "hadamard block size (incoherence=hadamard)", default=32, minimum=2),
            ParamSpec("channel_alpha", "float", "channel-scale exponent (incoherence=channel)", default=0.0, minimum=0.0, maximum=1.0),
        ),
    ),
    "lowrank_residual": ToolSpec(
        name="lowrank_residual",
        description="Terminal: keep a rank-r SVD factor in full precision and int8-quantize the residual.",
        apply=_lowrank_residual,
        terminal=True,
        params=(ParamSpec("rank", "int", "kept rank", default=16, minimum=1),),
    ),
}


def weight_bytes(module: nn.Module) -> int:
    """Total substrate bytes of a module's parameters and buffers."""
    total = 0
    for _, tensor in module.named_parameters(recurse=True):
        total += tensor.element_size() * tensor.numel()
    for _, tensor in module.named_buffers(recurse=True):
        total += tensor.element_size() * tensor.numel()
    return total


def menu_schema() -> list[dict[str, Any]]:
    """Self-describing schema of every tool, for the agent prompt or docs."""
    return [tool.schema() for tool in MENU.values()]


def validate_recipe(recipe: list[dict[str, Any]]) -> list[tuple[ToolSpec, dict[str, Any]]]:
    """Normalize and validate a recipe: known tools, valid params, terminal-last."""
    if not recipe:
        raise ValueError("recipe must contain at least one action")
    resolved: list[tuple[ToolSpec, dict[str, Any]]] = []
    for action in recipe:
        name = action.get("op") or action.get("name")
        tool = MENU.get(name)
        if tool is None:
            raise ValueError(f"unknown tool {name!r}")
        resolved.append((tool, tool.resolve(action.get("params", {}))))
    for i, (tool, _) in enumerate(resolved):
        if tool.terminal and i != len(resolved) - 1:
            raise ValueError(f"terminal tool {tool.name!r} must be the last action, found at position {i}")
    return resolved


def apply_recipe(module: nn.Linear, recipe: list[dict[str, Any]]) -> tuple[nn.Module, list[dict[str, Any]]]:
    """Execute a validated recipe on one tensor, returning the module and a size report."""
    resolved = validate_recipe(recipe)
    current: nn.Module = module
    reports: list[dict[str, Any]] = []
    for tool, params in resolved:
        current = tool.apply(current, params)
        reports.append({"op": tool.name, "terminal": tool.terminal, "weight_bytes": weight_bytes(current)})
    return current, reports
