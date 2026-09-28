from __future__ import annotations

import torch

from isoquant.techniques.trunc_svd import (
    randomized_svd,
    rank_for_energy,
    truncated_svd_or_full,
)


def _mat(seed: int = 0, m: int = 40, n: int = 24) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(m, n, generator=g)


def test_rank_for_energy_is_prefix():
    s = torch.tensor([4.0, 3.0, 2.0, 1.0])
    assert rank_for_energy(s, 1.0) == 4
    r = rank_for_energy(s, 0.5)
    assert 1 <= r <= 4
    # Higher energy never keeps less.
    assert rank_for_energy(s, 0.99) >= rank_for_energy(s, 0.9)
    try:
        rank_for_energy(s, 0.0)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for energy=0")


def test_randomized_svd_matches_full_on_small():
    w = _mat()
    u, s, vh = randomized_svd(w, 8, seed=0)
    u_f, s_f, vh_f = torch.linalg.svd(w, full_matrices=False)
    # Top singular values agree with the full SVD (power-iteration tolerance, worst
    # at the last kept direction of a near-isotropic matrix).
    assert torch.allclose(s, s_f[:8], rtol=5e-4, atol=1e-4)
    # The top block approximates W as well as the full SVD's does (the discarded tail
    # dominates; the two subspaces need not agree entrywise).
    top = u @ torch.diag(s) @ vh
    assert abs(float(((w - top) ** 2).sum()) - float(((w - u_f[:, :8] @ torch.diag(s_f[:8]) @ vh_f[:8, :]) ** 2).sum())) / float((w**2).sum()) < 0.05
    # Deterministic for a seed, different for another.
    u2, s2, vh2 = randomized_svd(w, 8, seed=0)
    assert torch.equal(u, u2) and torch.equal(s, s2)
    u3, _, _ = randomized_svd(w, 8, seed=1)
    assert not torch.equal(u3[:, 0], u[:, 0])


def test_randomized_svd_wide_and_clamps():
    w = _mat(m=8, n=60)  # wide: more columns than rows
    u, s, vh = randomized_svd(w, 5, seed=0)
    assert u.shape == (8, 5) and s.shape == (5,) and vh.shape == (5, 60)
    u_f, s_f, vh_f = torch.linalg.svd(w, full_matrices=False)
    assert torch.allclose(s, s_f[:5], rtol=5e-4, atol=1e-4)
    top = u @ torch.diag(s) @ vh
    assert abs(float(((w - top) ** 2).sum()) - float(((w - u_f[:, :5] @ torch.diag(s_f[:5]) @ vh_f[:5, :]) ** 2).sum())) / float((w**2).sum()) < 0.05
    # q beyond the rank: clamped to min(m, n), full SVD path.
    u, s, vh = randomized_svd(w, 999, seed=0)
    assert s.numel() == min(8, 60)
    assert u.shape == (8, 8) and vh.shape == (8, 60)


def test_truncated_svd_energy_decision_matches_full():
    w = _mat(seed=3)
    u_f, s_f, vh_f = torch.linalg.svd(w, full_matrices=False)
    total = float(w.pow(2).sum())
    for energy in (0.5, 0.9, 0.999):
        u, s, vh, rank, n_total = truncated_svd_or_full(w, 16, energy=energy, seed=0)
        rank_full = rank_for_energy(s_f, energy)
        assert rank == rank_full
        assert n_total == min(40, 24)
        # The kept block is the decided rank (one extra direction may ride along for the gap);
        # its error is the (1-energy) tail, up to the power-iteration tolerance.
        assert u.shape[0] == 40 and u.shape[1] >= rank and s.numel() >= rank
        recon = (u[:, :rank] * s[:rank]) @ vh[:rank, :]
        err = float((w - recon).pow(2).sum())
        assert err <= (1 - energy) * total * 1.05 + 1e-4 * total


def test_truncated_svd_energy_falls_back_to_full():
    # The energy crossing sits just beyond the top-q prefix: the full SVD must fire and
    # decide the exact rank. s^2 prefix sum is 0.55 of 0.5529 total; need = 0.995*total.
    torch.manual_seed(7)
    sv = torch.tensor([0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01])
    w = torch.diag(sv).repeat(6, 1)  # (48, 8)
    u, s, vh, rank, _ = truncated_svd_or_full(w, 5, energy=0.995, seed=0)
    s_f = torch.linalg.svd(w, full_matrices=False)[1]
    rank_full = rank_for_energy(s_f, 0.995)
    assert rank == rank_full
    assert u.shape[1] >= rank  # decided rank plus one gap direction


def test_truncated_svd_relative_floor_matches_full():
    w = _mat(seed=4)
    s_f = torch.linalg.svd(w, full_matrices=False)[1]
    for floor in (0.0, 0.05, 0.5):
        u, s, vh, rank, _ = truncated_svd_or_full(w, 12, relative_floor=floor, min_rank=2, seed=0)
        rank_full = max(2, int((s_f >= floor * s_f[0]).sum()))
        assert rank == rank_full


def test_truncated_svd_no_modes_returns_prefix():
    w = _mat(seed=5)
    u, s, vh, rank, n_total = truncated_svd_or_full(w, 10, seed=0)
    assert rank is None
    assert s.numel() == 10
    assert n_total == 24
    # Orthogonality of the truncated factors.
    assert torch.allclose(u.t() @ u, torch.eye(10), atol=1e-5)
