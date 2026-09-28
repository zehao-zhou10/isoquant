"""Deterministic truncated SVD with an exact full-SVD fallback.

The SVD-based techniques only ever need the top-r singular directions — or a rank
decision that is decidable from them — so a seeded power-iteration SVD
(Halkida–Martinsson) replaces the full SVD whenever it is sufficient. When the
decision needs more spectrum than the prefix covers, the full SVD runs and the
result is exactly the full-SVD one.
"""

from __future__ import annotations

import torch


def rank_for_energy(singular_values: torch.Tensor, energy: float) -> int:
    """Smallest rank whose squared singular values cover ``energy`` of the total."""
    if not 0 < energy <= 1:
        raise ValueError("energy must be in (0, 1]")
    squared = singular_values.float() ** 2
    cumulative = torch.cumsum(squared, dim=0) / squared.sum().clamp_min(1e-12)
    threshold = torch.tensor(energy, dtype=cumulative.dtype, device=cumulative.device)
    index = int(torch.searchsorted(cumulative, threshold).item())
    return min(index + 1, int(singular_values.numel()))


def _full_svd(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    u, s, vh = torch.linalg.svd(w, full_matrices=False)
    return u, s, vh


def randomized_svd(
    w: torch.Tensor,
    q: int,
    n_oversamples: int = 5,
    n_power_iter: int = 6,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Top-q truncated SVD of ``w`` (deterministic for a given seed).

    Returns ``(u, s, vh)`` with ``w ≈ u @ diag(s) @ vh`` on the top
    ``k = min(q, m, n)`` directions (u (m,k), s (k,), vh (k,n)). Seeded
    power iteration (Halkida–Martinsson): far cheaper than a full SVD for the
    top directions, at the cost of an iteration tolerance.
    """
    w = w.detach().float()
    m, n = w.shape
    k = min(int(q), m, n)
    if k <= 0:
        return w.new_zeros(m, 0), w.new_zeros(0), w.new_zeros(0, n)
    if k >= min(m, n):
        return _full_svd(w)
    if m >= n:
        u, s, vh = _rand_svd_tall(w, k, n_oversamples, n_power_iter, seed)
    else:
        # Wide matrix: SVD of W.T, then W = vh_t.T @ diag(s) @ u_t.T
        u_t, s, vh_t = _rand_svd_tall(w.t(), k, n_oversamples, n_power_iter, seed)
        u, vh = vh_t.t().contiguous(), u_t.t().contiguous()
    return u, s, vh


def _rand_svd_tall(
    w: torch.Tensor,
    k: int,
    n_oversamples: int,
    n_power_iter: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Top-k SVD of a tall matrix ``w`` (m >= n > k).

    Randomized range finder (Halkida–Martinsson): sketch the row space of ``w`` with a
    seeded Gaussian, power-iterate it, then SVD the small ``n x l`` sketch.
    """
    m, n = w.shape
    l = min(n, k + max(0, int(n_oversamples)))
    gen = torch.Generator(device=w.device).manual_seed(seed)
    omega = torch.randn(n, l, dtype=torch.float32, device=w.device, generator=gen)
    y = w @ omega  # m x l
    for _ in range(max(0, n_power_iter)):
        y = w @ (w.t() @ y)  # power iteration: amplifies the top column space
    q, _ = torch.linalg.qr(y)  # m x l orthonormal basis of the top column space
    b = q.t() @ w  # l x n sketch: b's left vectors span w's top column space, right vectors are w's right vectors
    ub, s, vb_t = torch.linalg.svd(b, full_matrices=False)  # b = ub @ diag(s) @ vb_t
    u = (q @ ub)[:, :k]  # m x k: exactly orthonormal
    v = vb_t.t()[:, :k]  # n x k: top right singular vectors of w
    vh = v.t().contiguous()
    return u.contiguous(), s[:k].contiguous(), vh


def truncated_svd_or_full(
    w: torch.Tensor,
    q: int,
    energy: float | None = None,
    relative_floor: float | None = None,
    min_rank: int = 1,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int | None, int]:
    """Truncated SVD when the rank decision is decidable from the top-q spectrum.

    Returns ``(u, s, vh, rank, n_total)``:

    - ``u``/``s``/``vh`` cover at least the decided ``rank`` directions (or all
      ``min(m, n)`` when the full fallback fired).
    - ``rank`` is the decided kept count for ``energy`` / ``relative_floor``
      modes (``min_rank`` applied); ``None`` when neither mode is set — the
      caller then picks from ``s``.
    - ``n_total`` is the true total rank ``min(m, n)`` (for reporting).

    The full SVD runs exactly when the top-q prefix cannot decide the rank
    (energy crossing or floor beyond the prefix edge), so the decision is
    identical to the full-SVD path in every case.
    """
    w = w.detach().float()
    m, n = w.shape
    k = min(int(q), m, n)
    total = float((w**2).sum())
    u, s, vh = randomized_svd(w, k, seed=seed)
    if energy is not None:
        need = energy * total
        cum = (s**2).cumsum(0)
        if cum[-1] >= need:
            # smallest prefix rank whose energy covers ``need`` (1-based).
            rank = max(1, int(torch.searchsorted(cum, torch.tensor(need)).item()) + 1)
            if rank >= len(s):
                # crossing at the prefix edge: fall back to the full SVD, and keep one
                # extra direction so the caller can read the gap s[rank-1]/s[rank].
                u_f, s_f, vh_f = _full_svd(w)
                rank = rank_for_energy(s_f, energy)
                r1 = min(rank + 1, min(m, n))
                return u_f[:, :r1], s_f[:r1], vh_f[:r1, :], rank, min(m, n)
            r1 = min(rank + 1, len(s))
            return u[:, :r1], s[:r1], vh[:r1, :], rank, min(m, n)
        u_f, s_f, vh_f = _full_svd(w)
        rank = rank_for_energy(s_f, energy)
        r1 = min(rank + 1, min(m, n))
        return u_f[:, :r1], s_f[:r1], vh_f[:r1, :], rank, min(m, n)
    if relative_floor is not None:
        floor = relative_floor * float(s[0])
        if s[-1] >= floor:
            u_f, s_f, vh_f = _full_svd(w)
            rank = max(min_rank, int((s_f >= relative_floor * float(s_f[0])).sum()))
            r1 = min(rank + 1, min(m, n))
            return u_f[:, :r1], s_f[:r1], vh_f[:r1, :], rank, min(m, n)
        rank = max(min_rank, int((s >= floor).sum()))
        r1 = min(rank + 1, len(s))
        return u[:, :r1], s[:r1], vh[:r1, :], rank, min(m, n)
    return u, s, vh, None, min(m, n)
