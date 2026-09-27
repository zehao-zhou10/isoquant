"""A CPU-feasible stand-in for the Qwen 3.8 27B hybrid, small enough to run the
full compress-and-score loop in tests.

It reuses the real model's *layer roles* (recurrence projections, output gate, SwiGLU
FFN, ``lm_head``) so ``classify_tensor``/``bits_for`` route them exactly as they would
on the 27B, while every dimension is tiny. Quality is not the point (the weights are
untrained); the point is that ``run_experiment`` can build, transform, and score a
model end-to-end without a GPU or a multi-gigabyte checkpoint.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from isoquant.registry import register
from isoquant.tasks.base import Task


class TinyHybridLM(nn.Module):
    def __init__(self, vocab_size: int = 32, hidden: int = 32, seed: int = 0) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden)
        # Gated-DeltaNet-style recurrence projections (int8-protected on the real model).
        self.in_proj_a = nn.Linear(hidden, hidden, bias=False)
        self.in_proj_b = nn.Linear(hidden, hidden, bias=False)
        self.in_proj_z = nn.Linear(hidden, hidden, bias=False)
        # SwiGLU FFN (int4 baseline on the real model).
        self.gate_proj = nn.Linear(hidden, 2 * hidden, bias=False)
        self.down_proj = nn.Linear(2 * hidden, hidden, bias=False)
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)
        generator = torch.Generator().manual_seed(seed)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.5, generator=generator)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        h = self.in_proj_a(h) + self.in_proj_b(h) + self.in_proj_z(h)
        h = h + self.down_proj(F.silu(self.gate_proj(h)))
        return self.lm_head(h)


@register("task")
class TinyHybrid(Task):
    name = "tiny_hybrid"

    def __init__(
        self,
        vocab_size: int = 32,
        hidden: int = 32,
        seq_len: int = 64,
        n_tokens: int = 512,
        seed: int = 7,
        **params: Any,
    ) -> None:
        super().__init__(
            vocab_size=vocab_size, hidden=hidden, seq_len=seq_len, n_tokens=n_tokens, seed=seed
        )
        self.vocab_size = int(vocab_size)
        self.hidden = int(hidden)
        self.seq_len = int(seq_len)
        self.n_tokens = int(n_tokens)
        self.seed = int(seed)
        generator = torch.Generator().manual_seed(self.seed)
        self.ids = torch.randint(0, self.vocab_size, (self.n_tokens,), generator=generator)

    def build_model(self) -> nn.Module:
        return TinyHybridLM(self.vocab_size, self.hidden, seed=self.seed)

    def train(self, model: nn.Module, device: str) -> nn.Module:
        return model

    def example_inputs(self, batch_size: int = 8) -> dict[str, torch.Tensor]:
        generator = torch.Generator().manual_seed(self.seed)
        return {
            "input_ids": torch.randint(0, self.vocab_size, (int(batch_size), self.seq_len), generator=generator)
        }

    def evaluate(self, model: nn.Module, device: str) -> dict[str, float]:
        model = model.to(device).eval()
        total_loss = 0.0
        total_correct = 0
        total = 0
        with torch.no_grad():
            for start in range(0, self.n_tokens - self.seq_len, self.seq_len):
                inp = self.ids[start : start + self.seq_len]
                target = self.ids[start + 1 : start + 1 + self.seq_len]
                logits = model(input_ids=inp.to(device)).float()
                loss = F.cross_entropy(logits.reshape(-1, self.vocab_size), target.reshape(-1))
                total_loss += float(loss) * target.numel()
                total_correct += int((logits.argmax(dim=-1) == target).sum())
                total += int(target.numel())
        ppl = math.exp(total_loss / max(total, 1))
        acc = total_correct / max(total, 1)
        return {"perplexity": ppl, "quality_score": acc, "accuracy": acc}
