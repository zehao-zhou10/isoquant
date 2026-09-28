from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

import torch.nn as nn


@dataclass
class EvalContext:
    """Shared context passed to techniques and metric collectors."""

    device: str
    seed: int
    batch_size: int = 16
    example_inputs: Any = None
    # Optional disjoint batches for overfit verification (train-proxy vs. held-out).
    train_inputs: Any = None
    heldout_inputs: Any = None
    calibration_batches: int = 8
    model_name: str | None = None
    trust_remote_code: bool = False
    # VRAM safety margin for the fresh per-layer transform budget check (GB).
    transform_safety_gb: float = 0.5


@dataclass
class MetricBundle:
    perplexity: float | None = None
    quality_score: float | None = None
    accuracy: float | None = None
    num_params: int = 0
    num_nonzero: int = 0
    sparsity: float = 0.0
    state_dict_bytes: int = 0
    dense_fp32_bytes: int = 0
    sparse_csr_estimate_bytes: int = 0
    quantized_weight_bytes: int | None = None
    compression_ratio: float | None = None
    accuracy_retention: float | None = None
    latency_ms_p50: float | None = None
    latency_ms_p95: float | None = None
    throughput_samples_s: float | None = None
    peak_memory_mb: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RunResult:
    experiment: str
    task: str
    technique: str
    technique_params: dict[str, Any]
    metrics: dict[str, Any]
    hardware: dict[str, Any]
    versions: dict[str, Any]
    seed: int
    duration_s: float
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    notes: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def named_modules_of_types(model: nn.Module, types: tuple[type, ...]) -> list[tuple[str, nn.Module]]:
    return [(name, module) for name, module in model.named_modules() if isinstance(module, types)]
