from __future__ import annotations

import torch.nn as nn

from isoquant.registry import register
from isoquant.techniques.base import Technique
from isoquant.types import EvalContext


@register("technique")
class BitsAndBytes4Bit(Technique):
    """Reload the model with bitsandbytes 4-bit NF4 weights (GPU recommended).

    Requires the original checkpoint id in `ctx.model_name` (set automatically by the runner).
    """

    name = "bitsandbytes_4bit"
    kind = "compressive"
    terminal = True

    def __init__(self, compute_dtype: str = "float16") -> None:
        super().__init__(compute_dtype=compute_dtype)
        self.compute_dtype_name = compute_dtype

    def apply(self, model: nn.Module, ctx: EvalContext) -> nn.Module:
        if not ctx.model_name:
            raise RuntimeError("bitsandbytes_4bit needs task.model_name in the experiment config")
        try:
            import torch
            from transformers import AutoModelForCausalLM, BitsAndBytesConfig
        except ImportError as exc:
            raise RuntimeError(
                "bitsandbytes_4bit requires transformers and bitsandbytes. "
                "Install with `pip install isoquant[bnb]`."
            ) from exc
        dtype = getattr(torch, self.compute_dtype_name)
        config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_quant_type="nf4",
        )
        return AutoModelForCausalLM.from_pretrained(
            ctx.model_name,
            quantization_config=config,
            device_map="auto" if ctx.device.startswith("cuda") else None,
            trust_remote_code=ctx.trust_remote_code,
        )
