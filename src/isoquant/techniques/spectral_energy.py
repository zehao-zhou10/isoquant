from __future__ import annotations

import torch
import torch.nn as nn

from isoquant.registry import register
from isoquant.techniques.base import Technique
from isoquant.techniques.trunc_svd import rank_for_energy, truncated_svd_or_full  # noqa: F401  (re-export)
from isoquant.types import EvalContext


def truncate_to_energy(weight: torch.Tensor, energy: float) -> torch.Tensor:
    u, s, vh, rank, _ = truncated_svd_or_full(weight, 64, energy=energy)
    return (u[:, :rank] * s[:rank]) @ vh[:rank, :]


@register("technique")
class SpectralEnergy(Technique):
    """Drop only the singular tail past an energy cutoff. Shape and dtype stay put.

    This is the improving-class version of a low-rank edit: substrate is
    unchanged, so it only wins if perplexity actually falls.

    A fixed rank of 16 on a Qwen linear is not that edit. The FFN down-projection
    is 5120 by 17408; rank 16 keeps about 0.3% of the smaller dimension. Use an
    energy cutoff near 1 if the goal is to shave a noise floor. The harness still
    has to show that the tail was noise rather than signal.
    """

    name = "spectral_energy"
    kind = "improving"

    def __init__(self, energy: float = 0.999) -> None:
        super().__init__(energy=energy)
        self.energy = energy

    def apply(self, model: nn.Module, ctx: EvalContext) -> nn.Module:
        del ctx
        model = model.eval()
        linears = [module for module in model.modules() if isinstance(module, nn.Linear)]
        if not linears:
            raise RuntimeError("spectral_energy found no nn.Linear layers")
        with torch.no_grad():
            for module in linears:
                original = module.weight.detach()
                module.weight.copy_(truncate_to_energy(original, self.energy).to(original.dtype))
        return model
