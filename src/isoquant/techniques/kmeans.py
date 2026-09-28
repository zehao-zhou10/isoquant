"""Shared k-means core: chunked distances, sample fit, early stop.

One implementation serves both ``quantize_vq`` (single codebook) and
``quantize_aqlm`` (additive codebooks); the distance passes run in row-chunks
so peak memory is ``chunk_size * k`` rather than ``N * k``.
"""

from __future__ import annotations

import torch


def _generator(seed: int) -> torch.Generator:
    # Index-draw ops (randperm/randint) are CPU ops: they require a CPU generator
    # regardless of where the data lives.
    return torch.Generator().manual_seed(seed)


def _assign(
    codes: torch.Tensor,
    data: torch.Tensor,
    codebook: torch.Tensor,
    chunk_size: int,
    dtype: torch.dtype | None,
) -> None:
    """Chunked nearest-centroid assignment (bf16 distances on CUDA: argmin is robust)."""
    n = data.shape[0]
    c2_book = (codebook**2).sum(-1)
    for s in range(0, n, chunk_size):
        c = data[s : s + chunk_size]
        if dtype is not None:
            c = c.to(dtype)
            cb = codebook.to(dtype)
            c2b = (cb**2).sum(-1)
        else:
            cb = codebook
            c2b = c2_book
        dist = (c**2).sum(-1)[:, None] - 2.0 * (c @ cb.t()) + c2b[None, :]
        codes[s : s + c.shape[0]] = dist.argmin(1)


def kmeans(
    data: torch.Tensor,
    k: int,
    iters: int = 25,
    seed: int = 0,
    chunk_size: int = 65536,
    fit_sample: int = 1_000_000,
    early_stop: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lloyd k-means over ``data`` (N×d) with ``k`` centroids.

    Returns ``(codes uint8 (N,), codebook float32 (k, d))``.

    - fits on a random ``fit_sample`` subset when N is larger (standard
      k-means practice; the final codes pass is always over the full data)
    - early-stops at a fixed point (no reassignment => codebook unchanged)
    - re-seeds dead centroids from random data points each pass
    - deterministic for a given seed.
    """
    n, d = data.shape
    k = min(int(k), n)
    dev = data.device
    gen = _generator(seed)
    perm = torch.randperm(n, generator=gen)
    codebook = data[perm[:k]].clone().float()
    fit_data = data
    if fit_sample and n > fit_sample:
        fit_data = data[perm[:fit_sample]]
    dtype = torch.bfloat16 if dev.type == "cuda" else None
    prev: torch.Tensor | None = None
    for _ in range(max(1, iters)):
        codes_fit = torch.empty(fit_data.shape[0], dtype=torch.uint8, device=dev)
        _assign(codes_fit, fit_data, codebook, chunk_size, dtype)
        counts = torch.bincount(codes_fit.long(), minlength=k).float()
        sums = torch.zeros_like(codebook)
        sums.scatter_add_(0, codes_fit[:, None].long().expand(-1, d), fit_data)
        live = counts > 0
        codebook[live] = sums[live] / counts[live, None]
        dead = ~live
        if dead.any():
            idx = torch.randint(0, n, (int(dead.sum()),), generator=gen).to(dev)
            codebook[dead] = data[idx]
        if early_stop and prev is not None and torch.equal(codes_fit, prev):
            break
        prev = codes_fit
    codes = torch.empty(n, dtype=torch.uint8, device=dev)
    _assign(codes, data, codebook, chunk_size, dtype)
    return codes, codebook
