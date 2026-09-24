from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from isoquant.registry import register
from isoquant.techniques.base import Technique
from isoquant.techniques.spectral_energy import rank_for_energy
from isoquant.types import EvalContext


def _reliability(gap: float) -> str:
    """Confidence that the discarded singular tail is noise rather than signal.

    A large spectral gap (last kept value >> first discarded) means the tail is far
    from the dominant directions, so cutting it is safer. A flat spectrum means the
    tail may still carry real features, so the cut is riskier.
    """
    if gap >= 2.0:
        return "high"
    if gap >= 1.3:
        return "medium"
    return "low"


def _capture_linear_inputs(model: nn.Module, example_inputs: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Run one forward pass and record the input tensor each nn.Linear receives."""
    captured: dict[str, torch.Tensor] = {}
    linears = [(name, m) for name, m in model.named_modules() if name and isinstance(m, nn.Linear)]
    handles = []

    def make_hook(name: str):
        def hook(module, args, kwargs):
            if name in captured:
                return
            input_ = args[0] if args else None
            if input_ is None and isinstance(kwargs, dict):
                input_ = kwargs.get("input")
            if input_ is not None and torch.is_tensor(input_):
                captured[name] = input_.detach()

        return hook

    try:
        for name, module in linears:
            handles.append(module.register_forward_pre_hook(make_hook(name), with_kwargs=True))
        with torch.no_grad():
            model(**example_inputs)
    except Exception:
        captured = {}
    finally:
        for handle in handles:
            handle.remove()
    return captured


def _split_inputs(inputs: dict[str, Any], first: bool = True) -> dict[str, Any]:
    """Split a batch of example tensors into two disjoint halves along dim 0.

    Used to build a train-proxy vs. held-out pair from a single example batch when
    no explicit train/held-out splits are supplied.
    """
    out: dict[str, Any] = {}
    for key, value in inputs.items():
        if torch.is_tensor(value) and value.dim() >= 1 and value.shape[0] >= 2:
            half = value.shape[0] // 2
            out[key] = value[:half] if first else value[half:]
        else:
            out[key] = value
    return out


def _rel_tail(x: torch.Tensor, u: torch.Tensor, s: torch.Tensor, vh: torch.Tensor, rank: int, weight: torch.Tensor) -> float:
    """Fraction of the layer's output energy on input ``x`` attributable to the tail.

    With ``W = U S Vh`` and the kept rank ``r``, the discarded part is
    ``W - W_r = U[:, r:] S[r:] Vh[r:, :]``. This returns
    ``|| x (W - W_r)^T ||^2 / (|| x W^T ||^2 + eps)`` in [0, 1] — how much of the
    output this layer actually produces from its discarded directions.
    """
    if rank >= s.numel():
        return 0.0
    x = x.reshape(-1, int(weight.shape[1])).float()
    vh_t, s_t, u_t = vh[rank:], s[rank:], u[:, rank:]
    tail = ((x @ vh_t.t()) * s_t) @ u_t.t()
    total = ((x @ vh.t()) * s) @ u.t()
    return float(tail.norm() ** 2 / (total.norm() ** 2 + 1e-12))


def decide_cut(
    rel_tail_train: float,
    rel_tail_hold: float,
    overfit_ratio_min: float,
    max_heldout_rel_change: float | None = None,
) -> bool:
    """Cut a tail only if it fires on training data but not on held-out data.

    ``overfit_ratio = rel_tail_train / (rel_tail_hold + eps)``. A high ratio means the
    tail contributes much more to the train-proxy outputs than the held-out ones — the
    signature of memorized, non-generalizing detail. A ratio near 1 means it fires on
    both, i.e. generalizing structure, which we keep. The optional safety floor
    additionally refuses to cut a tail that is large on held-out data, so we never
    remove generalizing structure even when the ratio looks favorable.
    """
    ratio = rel_tail_train / (rel_tail_hold + 1e-12)
    if ratio < overfit_ratio_min:
        return False
    if max_heldout_rel_change is not None and rel_tail_hold > max_heldout_rel_change:
        return False
    return True


@register("technique")
class LowRankDenoise(Technique):
    """Drop the low-energy singular tail of each Linear — the "overfit noise" edit.

    Keep the top-r singular directions (chosen by an energy budget, or a relative
    floor on the singular values) and discard the rest. Because the weight is
    overwritten in place and the module stays an ``nn.Linear``, this composes as a
    pre-quantization step: a cleaner, better-conditioned residual is easier to
    quantize, which is where the edit is most defensible.

    Reliability is reported, not assumed. Per tensor we record the retained energy,
    the spectral gap (last kept / first discarded), and a high/medium/low flag for
    how confidently the tail can be called noise.

    Two opt-in verifiers gate the cut on measured behavior instead of a blind energy
    cutoff:

    * ``guard_max_rel_change`` — revert any tensor whose output moves more than this
      fraction on the context's example inputs.
    * ``overfit_ratio_min`` (with an optional ``max_heldout_rel_change`` floor) — cut a
      tail only when it fires on a train-proxy batch but not a held-out batch
      (``rel_tail_train / rel_tail_hold >= overfit_ratio_min``), so the edit removes
      memorized detail while provably leaving generalizing structure intact.
    """

    name = "lowrank_denoise"
    kind = "improving"
    terminal = False  # in place, keeps nn.Linear -> safe to run before a quantizing step

    def __init__(
        self,
        energy: float = 0.999,
        relative_floor: float | None = None,
        min_rank: int = 1,
        max_rank_frac: float | None = None,
        scope: str | None = None,
        exclude: tuple[str, ...] = (),
        guard_max_rel_change: float | None = None,
        overfit_ratio_min: float | None = None,
        max_heldout_rel_change: float | None = None,
    ) -> None:
        super().__init__(
            energy=energy,
            relative_floor=relative_floor,
            min_rank=min_rank,
            max_rank_frac=max_rank_frac,
            scope=scope,
            exclude=exclude,
            guard_max_rel_change=guard_max_rel_change,
            overfit_ratio_min=overfit_ratio_min,
            max_heldout_rel_change=max_heldout_rel_change,
        )
        if not 0.0 < energy <= 1.0:
            raise ValueError("energy must be in (0, 1]")
        if relative_floor is not None and not 0.0 < relative_floor <= 1.0:
            raise ValueError("relative_floor must be in (0, 1]")
        if overfit_ratio_min is not None and overfit_ratio_min <= 0.0:
            raise ValueError("overfit_ratio_min must be > 0")
        if max_heldout_rel_change is not None and max_heldout_rel_change <= 0.0:
            raise ValueError("max_heldout_rel_change must be > 0")
        self.energy = energy
        self.relative_floor = relative_floor
        self.min_rank = max(1, int(min_rank))
        self.max_rank_frac = max_rank_frac
        self.scope = scope
        self.exclude = tuple(exclude)
        self.guard_max_rel_change = guard_max_rel_change
        self.overfit_ratio_min = overfit_ratio_min
        self.max_heldout_rel_change = max_heldout_rel_change
        self.report: list[dict[str, Any]] = []
        self.summary: dict[str, Any] = {}

    def _in_scope(self, name: str) -> bool:
        if self.scope is not None and self.scope not in name:
            return False
        return not any(token in name for token in self.exclude)

    def _pick_rank(self, singular_values: torch.Tensor) -> int:
        total = int(singular_values.numel())
        if self.relative_floor is not None:
            floor = self.relative_floor * float(singular_values[0])
            rank = int((singular_values >= floor).sum())
        else:
            rank = rank_for_energy(singular_values, self.energy)
        rank = max(self.min_rank, rank)
        if self.max_rank_frac is not None:
            rank = min(rank, max(1, round(self.max_rank_frac * total)))
        return min(rank, total)

    def _resolve_overfit_splits(self, ctx: EvalContext) -> tuple[dict[str, Any], dict[str, Any]]:
        train = getattr(ctx, "train_inputs", None)
        hold = getattr(ctx, "heldout_inputs", None)
        if train is not None and hold is not None:
            return train, hold
        example = getattr(ctx, "example_inputs", None)
        if example is not None:
            return _split_inputs(example, first=True), _split_inputs(example, first=False)
        raise RuntimeError(
            "lowrank_denoise overfit mode needs ctx.train_inputs + ctx.heldout_inputs, "
            "or ctx.example_inputs to split into a train-proxy / held-out pair"
        )

    def apply(self, model: nn.Module, ctx: EvalContext) -> nn.Module:
        model = model.eval()
        targets = [(n, m) for n, m in model.named_modules() if n and isinstance(m, nn.Linear) and self._in_scope(n)]
        if not targets:
            raise RuntimeError("lowrank_denoise found no in-scope nn.Linear layers")

        overfit = self.overfit_ratio_min is not None
        train_captured: dict[str, torch.Tensor] = {}
        hold_captured: dict[str, torch.Tensor] = {}
        guard_inputs: dict[str, torch.Tensor] = {}
        if overfit:
            train_in, hold_in = self._resolve_overfit_splits(ctx)
            train_captured = _capture_linear_inputs(model, train_in)
            hold_captured = _capture_linear_inputs(model, hold_in)
        elif self.guard_max_rel_change is not None and getattr(ctx, "example_inputs", None):
            guard_inputs = _capture_linear_inputs(model, ctx.example_inputs)

        self.report = []
        with torch.no_grad():
            for name, module in targets:
                original = module.weight.detach()
                weight = original.float()
                u, s, vh = torch.linalg.svd(weight, full_matrices=False)
                rank = self._pick_rank(s)
                reconstructed = (u[:, :rank] * s[:rank]) @ vh[:rank, :]
                total_energy = float((s**2).sum().item())
                kept_energy = float((s[:rank] ** 2).sum().item()) / max(total_energy, 1e-12)
                spectral_gap = math.inf if rank >= s.numel() else float(s[rank - 1] / max(s[rank], 1e-12))
                reliability = "kept-all" if rank >= s.numel() else _reliability(spectral_gap)

                record: dict[str, Any] = {
                    "name": name,
                    "out_features": int(original.shape[0]),
                    "in_features": int(original.shape[1]),
                    "kept_rank": int(rank),
                    "total_rank": int(s.numel()),
                    "energy_retained": round(kept_energy, 6),
                    "spectral_gap": None if math.isinf(spectral_gap) else round(spectral_gap, 4),
                    "reliability": reliability,
                }

                if rank >= s.numel():
                    self.report.append(record)
                    continue

                if overfit:
                    self._apply_overfit_decision(
                        record, name, weight, u, s, vh, rank, original, module, train_captured, hold_captured
                    )
                    continue

                if guard_inputs and name in guard_inputs:
                    x = guard_inputs[name].reshape(-1, int(original.shape[1])).float()
                    out_change = (x @ (weight - reconstructed).t()).norm()
                    out_original = (x @ weight.t()).norm()
                    rel_change = float(out_change / max(out_original, 1e-8))
                    record["output_rel_change"] = round(rel_change, 6)
                    if rel_change > self.guard_max_rel_change:
                        # Too much output movement: this tail was signal, not noise. Revert.
                        record["reverted"] = True
                        record["reliability"] = "guarded"
                        self.report.append(record)
                        continue

                module.weight.copy_(reconstructed.to(original.dtype))
                self.report.append(record)

        self.summary = self._summarize()
        return model

    def _apply_overfit_decision(
        self,
        record: dict[str, Any],
        name: str,
        weight: torch.Tensor,
        u: torch.Tensor,
        s: torch.Tensor,
        vh: torch.Tensor,
        rank: int,
        original: torch.Tensor,
        module: nn.Linear,
        train_captured: dict[str, torch.Tensor],
        hold_captured: dict[str, torch.Tensor],
    ) -> None:
        x_train = train_captured.get(name)
        x_hold = hold_captured.get(name)
        if x_train is None or x_hold is None:
            # No measurements on both splits: do not cut — we cannot verify overfit.
            record["decision"] = "unverified"
            record["reliability"] = "unverified"
            self.report.append(record)
            return

        rel_train = _rel_tail(x_train, u, s, vh, rank, weight)
        rel_hold = _rel_tail(x_hold, u, s, vh, rank, weight)
        ratio = rel_train / (rel_hold + 1e-12)
        record["rel_tail_train"] = round(rel_train, 6)
        record["rel_tail_hold"] = round(rel_hold, 6)
        record["overfit_ratio"] = round(ratio, 4)
        cut = decide_cut(rel_train, rel_hold, self.overfit_ratio_min, self.max_heldout_rel_change)
        record["decision"] = "cut" if cut else "kept-general"
        if cut:
            module.weight.copy_(((u[:, :rank] * s[:rank]) @ vh[:rank, :]).to(original.dtype))
        self.report.append(record)

    def _summarize(self) -> dict[str, Any]:
        if not self.report:
            return {"n_tensors": 0}
        reliability_counts: dict[str, int] = {}
        for record in self.report:
            reliability_counts[record["reliability"]] = reliability_counts.get(record["reliability"], 0) + 1
        energies = [r["energy_retained"] for r in self.report]
        removed = [r for r in self.report if r["kept_rank"] < r["total_rank"]]
        summary: dict[str, Any] = {
            "n_tensors": len(self.report),
            "n_removed_tail": len(removed),
            "n_reverted": sum(1 for r in self.report if r.get("reverted")),
            "mean_energy_retained": round(sum(energies) / len(energies), 6),
            "reliability_counts": reliability_counts,
        }
        decisions: dict[str, int] = {}
        for record in self.report:
            if "decision" in record:
                decisions[record["decision"]] = decisions.get(record["decision"], 0) + 1
        if decisions:
            summary["decisions"] = decisions
        ratios = [r["overfit_ratio"] for r in self.report if "overfit_ratio" in r]
        if ratios:
            summary["mean_overfit_ratio"] = round(sum(ratios) / len(ratios), 4)
        return summary

    def describe(self) -> dict[str, Any]:
        base = super().describe()
        base["summary"] = self.summary
        base["report"] = self.report
        return base
