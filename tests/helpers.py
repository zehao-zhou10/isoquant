from __future__ import annotations

import torch
import torch.nn as nn


class MiniCausalLM(nn.Module):
    """Minimal causal LM used only in unit tests (not a registered isoquant task)."""

    def __init__(self, vocab_size: int = 256, hidden: int = 64) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden)
        self.head = nn.Linear(hidden, vocab_size)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None):
        hidden = self.embed(input_ids)
        logits = self.head(hidden)
        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
            )
        return type("Out", (), {"loss": loss, "logits": logits})()
