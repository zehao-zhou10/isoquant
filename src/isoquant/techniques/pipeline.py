from __future__ import annotations

from typing import Any

import torch.nn as nn

from isoquant.registry import instantiate_technique, register
from isoquant.techniques.base import Technique
from isoquant.types import EvalContext


@register("technique")
class Pipeline(Technique):
    """An ordered chain of techniques applied in succession as a single transform.

    This is the unit of comparison: not one isolated technique, but several curated
    techniques linked front to back on the same model. Each step receives the
    previous step's output, so the order is part of the transform.

    Convention enforced here: non-terminal, in-place steps (denoising, pruning) run
    first; a terminal step that replaces ``nn.Linear`` with a quantized module
    (any of the int4/int8/low-rank quantizers) must be last. Nested pipelines are
    flattened, so the ordering invariant holds across the whole chain.
    """

    name = "pipeline"
    kind = "compressive"

    def __init__(self, steps: list[dict[str, Any] | str], label: str | None = None, **params: Any) -> None:
        resolved = self._resolve_steps(steps)
        if not resolved:
            raise ValueError("pipeline needs at least one step")
        self._validate_order(resolved)
        self.steps = resolved
        if label:
            self.name = str(label)
        reserved = {"label", "n_steps", "step_names"}
        extra = {key: value for key, value in params.items() if key not in reserved}
        super().__init__(
            label=label,
            n_steps=len(resolved),
            step_names=[getattr(step, "name", "step") for step in resolved],
            **extra,
        )
        self.step_reports: list[dict[str, Any]] = []

    @staticmethod
    def _resolve_steps(steps: list[dict[str, Any] | str]) -> list[Technique]:
        flat: list[Technique] = []
        for step in steps:
            spec = step if isinstance(step, dict) else {"name": step}
            if spec.get("name") == "pipeline":
                flat.extend(Pipeline._resolve_steps(list(spec.get("steps", []))))
                continue
            flat.append(instantiate_technique(spec))
        return flat

    @staticmethod
    def _validate_order(steps: list[Technique]) -> None:
        seen_terminal = False
        for step in steps:
            if seen_terminal and not getattr(step, "terminal", False) and getattr(step, "name", "") != "identity":
                raise ValueError(
                    f"pipeline step '{getattr(step, 'name', '?')}' runs after a terminal (quantizing) step; "
                    "weight-editing steps must come before it"
                )
            if getattr(step, "terminal", False):
                seen_terminal = True

    def apply(self, model: nn.Module, ctx: EvalContext) -> nn.Module:
        current = model
        self.step_reports = []
        for index, step in enumerate(self.steps):
            name = getattr(step, "name", "step")
            try:
                current = step.apply(current, ctx)
            except Exception as exc:
                raise RuntimeError(f"pipeline step {index} '{name}' failed: {exc}") from exc
            self.step_reports.append({"index": index, "name": name, "ok": True})
        return current

    def describe(self) -> dict[str, Any]:
        base = super().describe()
        base["steps"] = [step.describe() for step in self.steps]
        base["step_reports"] = self.step_reports
        return base
