from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import torch
import torch.nn as nn

from isoquant.qwen38 import classify_tensor

_SAMPLE_CAP = 1_000_000
_EPS = 1e-8


@dataclass
class TensorProfile:
    """Cheap, deterministic sensitivity signal for one ``nn.Linear``."""

    name: str
    role: str
    in_features: int
    out_features: int
    n_params: int
    outlier_ratio: float
    dynamic_range: float
    kurtosis: float
    row_cv: float
    score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RoleProfile:
    """Per-role aggregation the agent reasons over (a handful of rows, not hundreds)."""

    role: str
    n_tensors: int
    n_params: int
    mean_outlier_ratio: float
    max_outlier_ratio: float
    mean_kurtosis: float
    mean_dynamic_range: float
    mean_row_cv: float
    top_tensors: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _soft(value: float, cap: float) -> float:
    if cap <= 0:
        return 0.0
    return min(max(float(value), 0.0) / cap, 1.0)


def sensitivity_score(
    outlier_ratio: float,
    dynamic_range: float,
    kurtosis: float,
    row_cv: float,
) -> float:
    """Blend the signals into a 0..1 rank (heuristic; used to order prompt + demotions)."""
    return (
        0.40 * _soft(outlier_ratio, 0.10)
        + 0.30 * _soft(kurtosis, 12.0)
        + 0.20 * _soft(math.log(max(float(dynamic_range), 1.0)), 10.0)
        + 0.10 * _soft(row_cv, 1.5)
    )


def _weight_stats(weight: torch.Tensor) -> dict[str, float]:
    flat = weight.detach().reshape(-1)
    if flat.numel() > _SAMPLE_CAP:
        flat = flat[:: int(flat.numel() // _SAMPLE_CAP)]
    x = flat.float()
    abs_x = x.abs()
    median_abs = float(abs_x.median()) + _EPS
    outlier_ratio = float((abs_x > 8 * median_abs).float().mean())
    dynamic_range = float(abs_x.max() / median_abs)
    m2 = float(x.var(unbiased=False))
    m4 = float(x.pow(4).mean())
    kurtosis = (m4 / (m2 * m2) - 3.0) if m2 > _EPS else 0.0
    row_norms = torch.linalg.vector_norm(weight.detach(), dim=1)
    row_cv = float(row_norms.std() / row_norms.mean().clamp_min(_EPS)) if row_norms.numel() > 1 else 0.0
    return {
        "outlier_ratio": outlier_ratio,
        "dynamic_range": dynamic_range,
        "kurtosis": kurtosis,
        "row_cv": row_cv,
    }


def profile_model(model: nn.Module) -> list[TensorProfile]:
    """Profile every ``nn.Linear`` in the model (subsampled so it is memory-safe on 27B)."""
    out: list[TensorProfile] = []
    for name, module in model.named_modules():
        if not name or not isinstance(module, nn.Linear):
            continue
        weight = module.weight
        stats = _weight_stats(weight)
        score = sensitivity_score(
            stats["outlier_ratio"],
            stats["dynamic_range"],
            stats["kurtosis"],
            stats["row_cv"],
        )
        out.append(
            TensorProfile(
                name=name,
                role=classify_tensor(name),
                in_features=module.in_features,
                out_features=module.out_features,
                n_params=int(weight.numel()),
                outlier_ratio=stats["outlier_ratio"],
                dynamic_range=stats["dynamic_range"],
                kurtosis=stats["kurtosis"],
                row_cv=stats["row_cv"],
                score=score,
            )
        )
    return out


def _mean(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def aggregate_roles(profiles: list[TensorProfile], top_k: int = 2) -> list[RoleProfile]:
    by_role: dict[str, list[TensorProfile]] = {}
    for profile in profiles:
        by_role.setdefault(profile.role, []).append(profile)
    out: list[RoleProfile] = []
    for role, group in by_role.items():
        top = sorted(group, key=lambda p: p.score, reverse=True)[:top_k]
        out.append(
            RoleProfile(
                role=role,
                n_tensors=len(group),
                n_params=sum(p.n_params for p in group),
                mean_outlier_ratio=_mean([p.outlier_ratio for p in group]),
                max_outlier_ratio=max(p.outlier_ratio for p in group),
                mean_kurtosis=_mean([p.kurtosis for p in group]),
                mean_dynamic_range=_mean([p.dynamic_range for p in group]),
                mean_row_cv=_mean([p.row_cv for p in group]),
                top_tensors=[
                    {
                        "name": t.name,
                        "score": round(t.score, 3),
                        "outlier_ratio": round(t.outlier_ratio, 4),
                    }
                    for t in top
                ],
            )
        )
    out.sort(key=lambda r: r.n_params, reverse=True)
    return out


def round_profile(role: RoleProfile) -> dict[str, Any]:
    data = role.to_dict()
    for key in (
        "mean_outlier_ratio",
        "max_outlier_ratio",
        "mean_kurtosis",
        "mean_dynamic_range",
        "mean_row_cv",
    ):
        data[key] = round(float(data[key]), 4)
    return data


def prompt_payload(role_profiles: list[RoleProfile]) -> str:
    import json

    return json.dumps([round_profile(r) for r in role_profiles], separators=(",", ":"))


def tensor_spectrum(weight: torch.Tensor, k: int = 32) -> dict[str, float]:
    """Deterministic spectral shape: energy, gap, condition number, effective rank."""
    sv = torch.linalg.svdvals(weight.detach().float())
    if sv.numel() == 0:
        return {"energy": 1.0, "spectral_gap": 1.0, "condition_number": 1.0, "effective_rank": 1.0}
    k = min(k, sv.numel())
    total = (sv * sv).sum().clamp_min(_EPS)
    energy = float((sv[:k] * sv[:k]).sum() / total)
    spectral_gap = float(sv[k - 1] / sv[k].clamp_min(_EPS)) if sv.numel() > k else 1.0
    condition_number = float(sv[0] / sv[-1].clamp_min(_EPS))
    p = (sv * sv) / total
    effective_rank = float(math.exp(-float((p * p.clamp_min(_EPS).log()).sum())))
    return {
        "energy": energy,
        "spectral_gap": spectral_gap,
        "condition_number": condition_number,
        "effective_rank": effective_rank,
    }


def per_tensor_profile(module: nn.Linear, name: str) -> dict[str, Any]:
    """Per-tensor measurement for the agent: stats, sensitivity, and spectral shape."""
    weight = module.weight.detach().float()
    stats = _weight_stats(weight)
    return {
        "name": name,
        "role": classify_tensor(name),
        "in_features": int(module.in_features),
        "out_features": int(module.out_features),
        "n_params": int(weight.numel()),
        "outlier_ratio": stats["outlier_ratio"],
        "dynamic_range": stats["dynamic_range"],
        "kurtosis": stats["kurtosis"],
        "row_cv": stats["row_cv"],
        "score": sensitivity_score(
            stats["outlier_ratio"],
            stats["dynamic_range"],
            stats["kurtosis"],
            stats["row_cv"],
        ),
        "spectrum": tensor_spectrum(weight),
    }
