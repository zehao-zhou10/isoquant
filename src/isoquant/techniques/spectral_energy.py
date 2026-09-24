from __future__ import annotations

import torch
import torch.nn as nn

from isoquant.registry import register
from isoquant.techniques.base import Technique
from isoquant.types import EvalContext


def rank_for_energy(singular_values: torch.Tensor, energy: float) -> int:
    """Smallest rank whose squared singular values cover ``energy`` of the total."""
    if not 0 < energy <= 1:
        raise ValueError("energy must be in (0, 1]")
    squared = singular_values.float() ** 2
    cumulative = torch.cumsum(squared, dim=0) / squared.sum().clamp_min(1e-12)
    threshold = torch.tensor(energy, dtype=cumulative.dtype, device=cumulative.device)
    index = int(torch.searchsorted(cumulative, threshold).item())
    return min(index + 1, int(singular_values.numel()))


def truncate_to_energy(weight: torch.Tensor, energy: float) -> torch.Tensor:
    u, s, vh = torch.linalg.svd(weight.float(), full_matrices=False)
    rank = rank_for_energy(s, energy)
    return (u[:, :rank] * s[:rank]) @ vh[:rank, :]


@register("technique")
class SpectralEnergy(Technique):
    """Drop only the singular tail past an energy cutoff. Shape and dtype stay put.

    This is the improving-class version of a low-rank edit: substrate is
    unchanged, so density moves only if perplexity actually falls.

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
