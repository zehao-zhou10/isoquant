from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch.nn as nn

from isoquant.types import EvalContext


class Technique(ABC):
    """A transformation applied to a model, in place or returning a new one.

    Two in-scope classes, both pushing the **intelligence/size Pareto frontier**
    outward (intelligence per unit substrate, PrismML-style):
      - `compressive` — shrink substrate at ~constant intelligence (quantize, prune, low-rank).
      - `improving`   — raise intelligence at ~constant substrate (surgery, weight editing).

    Subclass this and decorate with `@register("technique")` to plug into the harness.
    """

    name: str = "technique"
    kind: str = "transform"  # "compressive" | "improving" | "transform" | "baseline"
    # True when this step replaces nn.Linear modules with something else (or reloads the
    # model), so a pipeline must not run a weight-editing step after it.
    terminal: bool = False

    def __init__(self, **params: Any) -> None:
        self.params = params

    @abstractmethod
    def apply(self, model: nn.Module, ctx: EvalContext) -> nn.Module:
        raise NotImplementedError

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "kind": self.kind, **self.params}
