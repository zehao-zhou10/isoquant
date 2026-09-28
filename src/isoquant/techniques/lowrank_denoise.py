from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from isoquant.registry import register
from isoquant.techniques.base import Technique
from isoquant.techniques.quant_grid import capture_linear_inputs
from isoquant.techniques.trunc_svd import randomized_svd, truncated_svd_or_full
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


def _rel_tail(x: torch.Tensor, weight: torch.Tensor, kept_weight: torch.Tensor) -> float:
    """Fraction of the layer's output energy on input ``x`` attributable to the tail.

    With ``W_kept`` the kept reconstruction, the discarded part is ``W - W_kept``.
    Returns ``|| x (W - W_kept)^T ||^2 / (|| x W^T ||^2 + eps)`` in [0, 1] — how much of
    the output this layer actually produces from its discarded directions. One matmul per
    norm (the old factor form needed a full SVD pass per term).
    """
    x = x.reshape(-1, int(weight.shape[1])).float()
    w = weight.detach().float()
    kept = kept_weight.detach().float()
    total = x @ w.t()
    tail = x @ (w - kept).t()
    return float(tail.norm() ** 2 / (total.norm() ** 2 + 1e-12))


def weighted_singular_energies(s: torch.Tensor, vh: torch.Tensor, c_x: torch.Tensor) -> torch.Tensor:
    """Activation-weighted energy of each singular direction.

    ``w_k = s_k^2 (v_k^T C_x v_k)``. When the input covariance ``C_x`` is the identity
    this is just ``s_k^2`` (plain energy); otherwise it reweights each direction by how
    much of the *actual* activation distribution it touches — a large-singular-value
    direction the activations never use drops in weight, and a small one they lean on
    rises. This is the activation-aware rank criterion (cf. SVD on ``W G_x^{1/2}`).
    """
    vh_f = vh.float()
    c_x = c_x.float()
    # diag(vh @ C_x @ vh^T)[k] = (vh @ C_x)[k] . vh[k]
    vcv = ((vh_f @ c_x) * vh_f).sum(dim=-1)
    return (s.float() ** 2) * vcv


def select_directions(
    energies: torch.Tensor,
    *,
    energy: float | None = None,
    relative_floor: float | None = None,
    min_rank: int = 1,
    max_rank_frac: float | None = None,
) -> list[int]:
    """Pick which singular directions to keep, ranked by a per-direction energy.

    ``relative_floor`` (preferred if set): keep directions with energy >= ``relative_floor``
    x the max. Otherwise ``energy``: the smallest set (highest energy first) covering
    ``energy`` of the total. ``min_rank`` / ``max_rank_frac`` bound the count, filling or
    cutting in energy order. Returns indices into the (SVD-ordered) singular vectors.
    """
    n = int(energies.numel())
    order = torch.argsort(energies, descending=True).tolist()
    if relative_floor is not None:
        max_e = float(energies[order[0]])
        keep = [k for k in order if float(energies[k]) >= relative_floor * max_e]
    elif energy is not None:
        total = float(energies.sum())
        acc, keep = 0.0, []
        for k in order:
            keep.append(k)
            acc += float(energies[k])
            if acc >= energy * total:
                break
    else:
        keep = list(order)
    if len(keep) < min_rank:
        for k in order:
            if k not in keep:
                keep.append(k)
            if len(keep) >= min_rank:
                break
    if max_rank_frac is not None:
        cap = max(1, round(max_rank_frac * n))
        if len(keep) > cap:
            keep = sorted(keep, key=lambda k: float(energies[k]), reverse=True)[:cap]
    return keep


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

    Rank selection is on plain Frobenius energy by default (input-agnostic). Set
    ``activation_aware=True`` to condition the rank on the activations: each direction
    is then ranked by its output-energy contribution under the input distribution,
    ``s_k^2 v_k^T C_x v_k``, so a large direction the data never uses can be dropped
    while a small one it leans on is kept. This needs a ``ctx.example_inputs``
    calibration batch (it is the activation-aware upgrade the plain SVD lacks).

    Two opt-in verifiers gate the cut on measured behavior instead of a blind energy
    cutoff:

    * ``guard_max_rel_change`` — revert any tensor whose discarded tail carries more than
      this *fraction of output energy* (‖x(W−W_r)ᵀ‖²/‖xWᵀ‖²) on the context's example
      inputs — the same scale as the overfit ratio, so both thresholds are comparable.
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
        activation_aware: bool = False,
        prefix: int = 64,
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
            activation_aware=activation_aware,
            prefix=prefix,
        )
        if not 0.0 < energy <= 1.0:
            raise ValueError("energy must be in (0, 1]")
        if relative_floor is not None and not 0.0 < relative_floor <= 1.0:
            raise ValueError("relative_floor must be in (0, 1]")
        if overfit_ratio_min is not None and overfit_ratio_min <= 0.0:
            raise ValueError("overfit_ratio_min must be > 0")
        if max_heldout_rel_change is not None and max_heldout_rel_change <= 0.0:
            raise ValueError("max_heldout_rel_change must be > 0")
        if activation_aware and overfit_ratio_min is not None:
            raise ValueError("activation_aware and overfit_ratio_min are mutually exclusive rank-selection modes")
        if prefix < 1:
            raise ValueError("prefix must be >= 1")
        self.energy = energy
        self.relative_floor = relative_floor
        self.min_rank = max(1, int(min_rank))
        self.max_rank_frac = max_rank_frac
        self.scope = scope
        self.exclude = tuple(exclude)
        self.guard_max_rel_change = guard_max_rel_change
        self.overfit_ratio_min = overfit_ratio_min
        self.max_heldout_rel_change = max_heldout_rel_change
        self.activation_aware = activation_aware
        self.prefix = int(prefix)
        self.report: list[dict[str, Any]] = []
        self.summary: dict[str, Any] = {}

    def _in_scope(self, name: str) -> bool:
        if self.scope is not None and self.scope not in name:
            return False
        return not any(token in name for token in self.exclude)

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
        activation_aware = self.activation_aware
        train_captured: dict[str, torch.Tensor] = {}
        hold_captured: dict[str, torch.Tensor] = {}
        act_captured: dict[str, torch.Tensor] = {}
        if overfit:
            train_in, hold_in = self._resolve_overfit_splits(ctx)
            train_captured = capture_linear_inputs(model, train_in)
            hold_captured = capture_linear_inputs(model, hold_in)
        else:
            need_capture = activation_aware or self.guard_max_rel_change is not None
            example = getattr(ctx, "example_inputs", None)
            if need_capture and example:
                act_captured = capture_linear_inputs(model, example)
            elif activation_aware:
                raise RuntimeError(
                    "lowrank_denoise activation_aware mode needs ctx.example_inputs "
                    "(a calibration batch) to condition the rank on the activations"
                )

        self.report = []
        with torch.no_grad():
            for name, module in targets:
                original = module.weight.detach()
                weight = original.float()
                m, in_features = original.shape
                n_total = min(m, in_features)
                weighted = None

                if activation_aware:
                    act = act_captured.get(name)
                    if act is None:
                        raise RuntimeError(f"lowrank_denoise activation_aware: no calibration input captured for {name}")
                    x = act.reshape(-1, in_features).float()
                    c_x = (x.t() @ x) / max(int(x.shape[0]), 1)
                    # Candidate set: top-`prefix` directions by plain energy (seeded
                    # truncated SVD); the activation-weighted energy is computed only on
                    # those, so the v_k^T C_x v_k term costs prefix*in^2, not in^3.
                    u, s, vh = randomized_svd(weight, max(self.prefix, self.min_rank), seed=0)
                    n = int(s.numel())
                    weighted = weighted_singular_energies(s, vh, c_x)
                    kept = select_directions(
                        weighted,
                        energy=self.energy,
                        relative_floor=self.relative_floor,
                        min_rank=self.min_rank,
                        max_rank_frac=self.max_rank_frac,
                    )
                    rank_basis = "activation"
                else:
                    u, s, vh, rank_dec, _ = truncated_svd_or_full(
                        weight,
                        max(self.prefix, self.min_rank),
                        energy=self.energy,
                        relative_floor=self.relative_floor,
                        min_rank=self.min_rank,
                        seed=0,
                    )
                    n = int(s.numel())
                    rank = rank_dec if rank_dec is not None else 0
                    if self.max_rank_frac is not None:
                        rank = min(rank, max(1, round(self.max_rank_frac * n_total)))
                    kept = list(range(rank))
                    rank_basis = "energy"

                reconstructed = (u[:, kept] * s[kept]) @ vh[kept, :]
                kept_rank = len(kept)
                total_energy = float((weight**2).sum().item())
                kept_energy = float((s[kept] ** 2).sum().item()) / max(total_energy, 1e-12)
                kept_set = set(kept)
                if kept_rank >= n_total:
                    spectral_gap = math.inf
                    reliability = "kept-all"
                elif rank_basis == "energy":
                    spectral_gap = float(s[kept_rank - 1] / max(s[kept_rank], 1e-12))
                    reliability = _reliability(spectral_gap)
                else:
                    kept_w = [float(weighted[k]) for k in kept]
                    disc_w = [float(weighted[k]) for k in range(n) if k not in kept_set]
                    spectral_gap = (min(kept_w) / max(max(disc_w), 1e-12)) if disc_w else math.inf
                    reliability = _reliability(spectral_gap) if disc_w else "kept-all"

                record: dict[str, Any] = {
                    "name": name,
                    "out_features": m,
                    "in_features": in_features,
                    "kept_rank": kept_rank,
                    "total_rank": n_total,
                    "kept_directions": sorted(kept),
                    "energy_retained": round(kept_energy, 6),
                    "rank_basis": rank_basis,
                    "spectral_gap": None if math.isinf(spectral_gap) else round(spectral_gap, 4),
                    "reliability": reliability,
                }
                if weighted is not None:
                    total_w = float(weighted.sum())
                    record["weighted_energy_retained"] = round(float(weighted[kept].sum()) / max(total_w, 1e-12), 6)

                if kept_rank >= n_total:
                    self.report.append(record)
                    continue

                if overfit:
                    self._apply_overfit_decision(
                        record, name, weight, reconstructed, original, module, train_captured, hold_captured
                    )
                    continue

                if self.guard_max_rel_change is not None and act_captured and name in act_captured:
                    x = act_captured[name].reshape(-1, int(original.shape[1])).float()
                    # Same scale as the overfit path: fraction of output *energy* (squared),
                    # so a threshold here means the same thing as one in the overfit branch.
                    rel_change = _rel_tail(x, weight, reconstructed)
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
        kept_weight: torch.Tensor,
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

        rel_train = _rel_tail(x_train, weight, kept_weight)
        rel_hold = _rel_tail(x_hold, weight, kept_weight)
        ratio = rel_train / (rel_hold + 1e-12)
        record["rel_tail_train"] = round(rel_train, 6)
        record["rel_tail_hold"] = round(rel_hold, 6)
        record["overfit_ratio"] = round(ratio, 4)
        cut = decide_cut(rel_train, rel_hold, self.overfit_ratio_min, self.max_heldout_rel_change)
        record["decision"] = "cut" if cut else "kept-general"
        if cut:
            module.weight.copy_(kept_weight.to(original.dtype))
        self.report.append(record)

    def _summarize(self) -> dict[str, Any]:
        if not self.report:
            return {"n_tensors": 0}
        reliability_counts: dict[str, int] = {}
        for record in self.report:
            reliability_counts[record["reliability"]] = reliability_counts.get(record["reliability"], 0) + 1
        energies = [r["energy_retained"] for r in self.report]
        removed = [r for r in self.report if r["kept_rank"] < r["total_rank"] and not r.get("reverted")]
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
