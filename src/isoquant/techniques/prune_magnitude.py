from __future__ import annotations

import torch.nn as nn
import torch.nn.utils.prune as prune

from isoquant.registry import register
from isoquant.techniques.base import Technique
from isoquant.types import EvalContext, named_modules_of_types


@register("technique")
class PruneMagnitude(Technique):
    """Unstructured L1 magnitude sparsity on Linear weights.

    Zero out the ``amount`` fraction of the smallest-magnitude weights per Linear
    and bake the mask in. Sparsity is the one compression axis the quantization
    stack does not touch. It shows up in ``sparsity`` / ``num_nonzero`` /
    ``sparse_csr_estimate_bytes`` (not dense bytes), so here it is a sparsity
    robustness probe and a precursor to structured or sparse-aware storage rather
    than a direct frontier win. Convs, norms, and embeddings are left at full
    precision, consistent with the other techniques.
    """

    name = "prune_magnitude"
    kind = "compressive"

    def __init__(self, amount: float = 0.5) -> None:
        if not 0.0 <= amount < 1.0:
            raise ValueError("amount must be in [0, 1)")
        super().__init__(amount=amount)
        self.amount = amount

    def apply(self, model: nn.Module, ctx: EvalContext) -> nn.Module:
        del ctx
        model = model.eval()
        targets = named_modules_of_types(model, (nn.Linear,))
        if not targets:
            raise RuntimeError("prune_magnitude found no nn.Linear layers")
        for _, module in targets:
            prune.l1_unstructured(module, name="weight", amount=self.amount)
            prune.remove(module, "weight")
        return model
