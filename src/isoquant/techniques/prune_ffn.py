from __future__ import annotations

from collections import defaultdict

import torch
import torch.nn as nn

from isoquant.registry import register
from isoquant.techniques.base import Technique
from isoquant.types import EvalContext

# SwiGLU feed-forward naming: Qwen/HF names plus the repo classifier aliases.
_GATE = ("gate_proj", "ffn_gate")
_UP = ("up_proj", "ffn_up")
_DOWN = ("down_proj", "ffn_down")


def _importance(gate: nn.Linear, up: nn.Linear, down: nn.Linear) -> torch.Tensor:
    """Per-intermediate-channel score: gate row norm + up row norm + down column norm."""
    gate_n = gate.weight.detach().float().norm(dim=1)
    up_n = up.weight.detach().float().norm(dim=1)
    down_n = down.weight.detach().float().norm(dim=0)
    return gate_n + up_n + down_n


def _replace_linear(module: nn.Linear, weight: torch.Tensor, bias: torch.Tensor | None) -> None:
    module.weight = nn.Parameter(weight.detach().clone(), requires_grad=False)
    if bias is None:
        module.register_parameter("bias", None)
    else:
        module.bias = nn.Parameter(bias.detach().clone(), requires_grad=False)


@register("technique")
class PruneFFN(Technique):
    """Structured SwiGLU pruning: drop the weakest intermediate channels per layer.

    The quantizers in this stack shrink bytes-per-weight; this shrinks the number
    of weights. For each ``gate_proj/up_proj/down_proj`` group, keep
    ``keep = max(1, round(keep_fraction * I))`` of the ``I`` intermediate channels,
    chosen by combined gate/up/down channel norm. Gate and up keep those ``keep``
    output rows, down keeps those ``keep`` input columns, so the block stays a
    valid ``hidden -> hidden`` map and dense ``actual_weight_bytes`` (numel * dtype)
    drops. Embeddings, norms, convs, and the attention/linear-attention blocks are
    untouched, so no cross-layer surgery is needed.
    """

    name = "prune_ffn"
    kind = "compressive"

    def __init__(self, keep_fraction: float = 0.5) -> None:
        if not 0.0 < keep_fraction <= 1.0:
            raise ValueError("keep_fraction must be in (0, 1]")
        super().__init__(keep_fraction=keep_fraction)
        self.keep_fraction = keep_fraction

    def _groups(self, model: nn.Module) -> list[dict[str, nn.Linear]]:
        by_parent: dict[str, dict[str, nn.Linear]] = defaultdict(dict)
        for name, module in model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            parent, _, leaf = name.rpartition(".")
            by_parent[parent][leaf] = module
        groups: list[dict[str, nn.Linear]] = []
        for leaves in by_parent.values():
            gate = next((leaves[k] for k in _GATE if k in leaves), None)
            up = next((leaves[k] for k in _UP if k in leaves), None)
            down = next((leaves[k] for k in _DOWN if k in leaves), None)
            if gate and up and down and gate.out_features == up.out_features == down.in_features:
                groups.append({"gate": gate, "up": up, "down": down})
        return groups

    def apply(self, model: nn.Module, ctx: EvalContext) -> nn.Module:
        del ctx
        model = model.eval()
        groups = self._groups(model)
        if not groups:
            raise RuntimeError("prune_ffn found no SwiGLU (gate_proj/up_proj/down_proj) groups")
        for group in groups:
            gate, up, down = group["gate"], group["up"], group["down"]
            inter = gate.out_features
            keep = max(1, int(round(inter * self.keep_fraction)))
            if keep >= inter:
                continue
            idx = torch.topk(_importance(gate, up, down), keep).indices.sort().values
            with torch.no_grad():
                _replace_linear(gate, gate.weight[idx], gate.bias[idx] if gate.bias is not None else None)
                gate.out_features = keep
                _replace_linear(up, up.weight[idx], up.bias[idx] if up.bias is not None else None)
                up.out_features = keep
                _replace_linear(down, down.weight[:, idx], down.bias)
                down.in_features = keep
        return model
