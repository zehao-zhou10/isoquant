from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


def _logits_of(model: nn.Module, batch: Any) -> torch.Tensor:
    if isinstance(batch, dict):
        out = model(**batch)
    else:
        out = model(batch)
    logits = getattr(out, "logits", None)
    if logits is None:
        logits = out[0] if isinstance(out, (tuple, list)) else out
    if not torch.is_tensor(logits):
        raise TypeError("model forward did not return logits")
    return logits


@torch.no_grad()
def measure_kl(
    original: nn.Module,
    compressed: nn.Module,
    example_inputs: Any,
    device: str,
) -> dict[str, float]:
    """Mean KL between original and compressed next-token distributions.

    D_KL(P_original || P_compressed) on the same inputs. Lower means the
    compressed model still assigns probability where the original was confident.
    This is a cheap behavioral proxy, not a substitute for a full eval suite.
    """
    original = original.to(device).eval()
    compressed = compressed.to(device).eval()

    batch: Any = example_inputs
    if isinstance(batch, dict):
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
    elif torch.is_tensor(batch):
        batch = batch.to(device)

    logits_o = _logits_of(original, batch).float()
    logits_c = _logits_of(compressed, batch).float()
    rows = min(logits_o.shape[0], logits_c.shape[0])
    steps = min(logits_o.shape[1], logits_c.shape[1]) if logits_o.ndim >= 2 else 1
    vocab = min(logits_o.shape[-1], logits_c.shape[-1])
    logits_o = logits_o[:rows, :steps, :vocab] if logits_o.ndim >= 3 else logits_o[:rows, :vocab]
    logits_c = logits_c[:rows, :steps, :vocab] if logits_c.ndim >= 3 else logits_c[:rows, :vocab]

    log_p = torch.log_softmax(logits_o, dim=-1)
    log_q = torch.log_softmax(logits_c, dim=-1)
    p = log_p.exp()
    kl = torch.sum(p * (log_p - log_q), dim=-1).reshape(-1)
    return {
        "kl_mean": float(kl.mean().item()),
        "kl_p50": float(kl.median().item()),
        "kl_max": float(kl.max().item()),
    }
