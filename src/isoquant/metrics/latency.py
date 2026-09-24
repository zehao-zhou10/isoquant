from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn


def _to_device(batch: Any, device: str) -> Any:
    if torch.is_tensor(batch):
        return batch.to(device)
    if isinstance(batch, dict):
        return {k: _to_device(v, device) for k, v in batch.items()}
    if isinstance(batch, (list, tuple)):
        return type(batch)(_to_device(v, device) for v in batch)
    return batch


def _forward(model: nn.Module, batch: Any) -> None:
    if isinstance(batch, dict):
        model(**batch)
    else:
        model(batch)


def measure_latency(
    model: nn.Module,
    example_inputs: Any,
    device: str,
    warmup: int = 5,
    iterations: int = 20,
) -> dict[str, float]:
    model = model.to(device)
    model.eval()
    batch = _to_device(example_inputs, device)
    if torch.is_tensor(batch):
        batch_size = int(batch.shape[0])
    elif isinstance(batch, dict):
        first = next(iter(batch.values()))
        batch_size = int(first.shape[0]) if torch.is_tensor(first) else 1
    else:
        batch_size = 1

    with torch.no_grad():
        for _ in range(warmup):
            _forward(model, batch)
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()

        times: list[float] = []
        for _ in range(iterations):
            if device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()
            start = time.perf_counter()
            _forward(model, batch)
            if device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000.0)

    arr = np.array(times, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    mean_s = float(arr.mean() / 1000.0)
    throughput = batch_size / mean_s if mean_s > 0 else 0.0
    return {
        "latency_ms_p50": p50,
        "latency_ms_p95": p95,
        "throughput_samples_s": throughput,
    }


def measure_peak_memory_mb(model: nn.Module, example_inputs: Any, device: str) -> float | None:
    if not (device.startswith("cuda") and torch.cuda.is_available()):
        return None
    torch.cuda.reset_peak_memory_stats()
    model = model.to(device)
    batch = _to_device(example_inputs, device)
    with torch.no_grad():
        _forward(model, batch)
        torch.cuda.synchronize()
    return float(torch.cuda.max_memory_allocated() / (1024 * 1024))
