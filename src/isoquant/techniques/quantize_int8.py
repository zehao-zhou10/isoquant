from __future__ import annotations

import torch
import torch.nn as nn

from isoquant.registry import register
from isoquant.techniques.base import Technique
from isoquant.techniques.quant_grid import GroupIntLinear, set_submodule
from isoquant.types import EvalContext


def int8_group_linear(linear: nn.Linear, group_size: int) -> GroupIntLinear:
    """Round ``linear``'s weights to a per-group int8 grid (no error compensation).

    Each group of ``group_size`` input channels shares one absmax scale; weights round to
    the nearest int8 level in [-127, 127]. Dequant at forward is ``codes * scale[:, group_of]``
    (see ``GroupIntLinear``), so this runs on GPU like the 4-bit linears.
    """
    w = linear.weight.detach().float()
    out, in_ = w.shape
    ng = (in_ + group_size - 1) // group_size
    scale = torch.empty(out, ng, device=w.device)
    for gi in range(ng):
        sl, el = gi * group_size, min((gi + 1) * group_size, in_)
        scale[:, gi] = w[:, sl:el].abs().amax(dim=1) / 127.0
    group_of = torch.arange(in_, device=w.device) // group_size
    codes = torch.round(w / scale[:, group_of].clamp_min(1e-8)).clamp(-127, 127).to(torch.int8)
    module = GroupIntLinear(in_, out, 8, group_size, bias=linear.bias is not None, hadamard_block=0)
    module.load(codes, scale, linear.bias)
    return module


@register("technique")
class QuantizeInt8(Technique):
    """Plain per-group INT8 weight-only reference (the torch equivalent of a Q8 GGUF).

    Unlike ``quantize_dynamic`` (CPU-only) this dequants to the input dtype at forward, so it
    runs on GPU and is directly comparable to the 4-bit candidates. Near-lossless: int8 has
    256 levels per group, so it should sit just under bf16. No Hessian, no calibration.
    """

    name = "quantize_int8"
    kind = "compressive"
    terminal = True

    def __init__(self, group_size: int = 128) -> None:
        super().__init__(group_size=group_size)
        self.group_size = group_size

    def apply(self, model: nn.Module, ctx: EvalContext) -> nn.Module:
        model = model.eval()
        named = [(name, m) for name, m in model.named_modules() if name and isinstance(m, nn.Linear)]
        if not named:
            raise RuntimeError("quantize_int8 found no nn.Linear layers")
        for name, module in named:
            set_submodule(model, name, int8_group_linear(module, self.group_size))
        return model
