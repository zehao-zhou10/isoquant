"""A real, same-architecture Qwen 3.5 testbed for ``run_experiment``.

Unlike ``tiny_hybrid`` (an untrained stand-in), this loads a real ``Qwen3_5ForCausalLM`` —
the same ``qwen3_5`` Gated-DeltaNet hybrid family as the 27B — small enough to load and
score on CPU. ``classify_tensor``/``bits_for`` therefore route the genuine
``in_proj_a/b`` (recurrence), ``in_proj_z`` (output gate), ``lm_head``, and the FFN /
full-attention linears exactly as on the 27B, and the perplexity numbers are a genuine
before/after of the quantization rather than a loop smoke-test.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from isoquant.registry import register
from isoquant.tasks.base import Task

_CALIB = (
    "Quantization compresses the weights of a neural network by mapping many real values "
    "onto a small grid of representable codes. Per-group methods assign one scale per group "
    "of columns so that each group can use its own range, which reduces the error introduced "
    "by rounding. Calibration-based schemes such as GPTQ go further and adjust each weight "
    "using the input statistics of the layer, trading a small amount of throughput at "
    "quantization time for a much lower reconstruction error. Incoherence methods, in the "
    "spirit of QuaRot, rotate the weights and activations with a Hadamard matrix first, so "
    "that no single column carries a large outlier and the grid is used more evenly across "
    "the whole layer, which is why it helps most when a few channels are much larger than "
    "the rest."
)

_EVAL = (
    "A language model assigns a probability to every possible continuation of a text. The "
    "perplexity of the model on a corpus is the geometric mean of the inverse probability "
    "that it assigns to the tokens actually observed in the text. Lower perplexity means the "
    "model is surprised less by the data and therefore fits it better. When we quantize the "
    "weights, the forward pass changes slightly, so the probabilities shift and the "
    "perplexity usually rises a little. The size of that rise is a cheap proxy for how much "
    "quality we gave up in exchange for the reduction in model size, and it is the number we "
    "compare across different quantization methods to judge which one is best."
)


@register("task")
class RealQwen(Task):
    name = "real_qwen"

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3.5-0.8B",
        dtype: str = "float32",
        seq_len: int = 256,
        **params: Any,
    ) -> None:
        super().__init__(model_name=model_name, dtype=dtype, seq_len=seq_len)
        self.model_name = model_name
        self.dtype = dtype
        self.seq_len = int(seq_len)
        self._tok = None

    def _get_tokenizer(self):
        if self._tok is None:
            from transformers import AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(self.model_name)
        return self._tok

    def build_model(self) -> nn.Module:
        from transformers import Qwen3_5ForCausalLM

        dtype = getattr(torch, self.dtype, torch.float32)
        model = Qwen3_5ForCausalLM.from_pretrained(self.model_name, dtype=dtype)
        return model.eval().cpu()

    def train(self, model: nn.Module, device: str) -> nn.Module:
        return model

    def _batch(self, text: str, batch_size: int) -> torch.Tensor:
        ids = list(self._get_tokenizer()(text, add_special_tokens=False).input_ids)
        seq = self.seq_len
        chunks = [ids[i : i + seq] for i in range(0, len(ids), seq) if len(ids[i : i + seq]) == seq]
        if not chunks:
            chunks = [(ids + [0] * seq)[:seq]]
        picked = [chunks[i % len(chunks)] for i in range(batch_size)]
        return torch.tensor(picked, dtype=torch.long)

    def example_inputs(self, batch_size: int = 4) -> dict[str, torch.Tensor]:
        return {"input_ids": self._batch(_CALIB, batch_size)}

    def evaluate(self, model: nn.Module, device: str) -> dict[str, float]:
        model = model.to(device).eval()
        ids = list(self._get_tokenizer()(_EVAL, add_special_tokens=False).input_ids)[: self.seq_len * 2]
        x = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.no_grad():
            logits = model(input_ids=x).logits.float()
        shift_logits = logits[:, :-1, :].reshape(-1, logits.size(-1))
        shift_target = x[0, 1:].reshape(-1)
        loss = F.cross_entropy(shift_logits, shift_target)
        ppl = math.exp(float(loss))
        return {"perplexity": ppl, "quality_score": 1.0 / max(ppl, 1e-9), "accuracy": None}
