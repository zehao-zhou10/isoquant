"""Benchmark the pre-change vs post-change compute of the technique optimizations.

Measures, on the local GPU, the old (HEAD) implementations against the new ones:

- ``gptq_group``          old per-column loop  ->  new block GPTQ (+ vectorized group scales)
- ``randomized_svd``      (vs the full ``torch.linalg.svd`` the old code called)
- ``vq_codebook``         old inline k-means   ->  new shared k-means (early stop / sample fit)
- ``spinquant_fit``       old full-batch safeguard + per-column GPTQ  ->  new subsampled safeguard + block GPTQ
- ``aqlm_refine``         old (B x out) error mats  ->  new row-banded form
- ``capture_linear_inputs`` old always-forward  ->  new content-keyed cache hit

Old implementations are pulled from the pinned pre-optimization commit at runtime
(AST-extracted, so no transcription drift) and run against the same synthetic
Qwen-3.8-27B-shaped matrices.

Usage:  python examples/bench_techniques.py [--cpu]
"""

from __future__ import annotations

import ast
import argparse
import os
import subprocess
import sys
import time

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from isoquant.techniques import quant_grid, quantize_aqlm, quantize_gptq, quantize_spinquant, quantize_vq  # noqa: E402
from isoquant.techniques.trunc_svd import randomized_svd  # noqa: E402

# ---------------------------------------------------------------- old code (pinned pre-optimization commit)

# The "old" implementations are pinned to the pre-optimization commit so the
# comparison stays valid after the new code lands on HEAD.
_OLD_REV = "71a002d3b1a053392f528d55d6500b539bcec165"


def _old_functions(path: str, names: tuple) -> dict:
    """Extract top-level function defs from the pinned pre-optimization revision."""
    src = subprocess.run(["git", "show", f"{_OLD_REV}:{path}"], capture_output=True, text=True, cwd=ROOT).stdout
    tree = ast.parse(src)
    keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    missing = set(names) - {n.name for n in keep}
    if missing:
        raise RuntimeError(f"{path}: {missing} not found at HEAD")
    mod = ast.Module(body=keep, type_ignores=[])
    ns = {
        "torch": torch,
        "nn": nn,
        "block_hadamard": quant_grid.block_hadamard,
        "fitting_hadamard_block": quant_grid.fitting_hadamard_block,
        "GroupIntLinear": quant_grid.GroupIntLinear,
    }
    exec(compile(mod, path, "exec"), ns)
    return {n.name: ns[n.name] for n in keep}


_old_gptq_mod = _old_functions(
    "src/isoquant/techniques/quantize_gptq.py", ("_qmax", "group_scales", "gptq_group")
)
_gptq_group_old = _old_gptq_mod["gptq_group"]
_group_scales_old = _old_gptq_mod["group_scales"]
_old_vq_mod = _old_functions("src/isoquant/techniques/quantize_vq.py", ("vq_codebook",))
_vq_codebook_old = _old_vq_mod["vq_codebook"]
_old_sq_mod = _old_functions(
    "src/isoquant/techniques/quantize_spinquant.py",
    ("_cayley", "_apply_rot", "_apply_rot_t", "spinquant_fit"),
)
# the old fit called the old gptq_group: bind it in explicitly
_old_sq_mod["spinquant_fit"].__globals__["gptq_group"] = _gptq_group_old
_spinquant_fit_old = _old_sq_mod["spinquant_fit"]
_old_aqlm_mod = _old_functions(
    "src/isoquant/techniques/quantize_aqlm.py", ("_kmeans", "aqlm_refine", "_aqlm_dequant")
)
_aqlm_refine_old = _old_aqlm_mod["aqlm_refine"]


def _capture_old(model, example_inputs):
    return quant_grid._capture_forward(model, example_inputs)


# ---------------------------------------------------------------- synthetic data

def _tensor(*shape, seed=0, **kw):
    gen = torch.Generator(device=DEVICE).manual_seed(seed) if DEVICE == "cuda" else torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=gen, device=DEVICE)


def _calib(in_features, b=1024, seed=1):
    x = _tensor(b, in_features, seed=seed)
    # anisotropic: a couple of outlier channels, like real FFN activations
    x[:, 0] *= 4.0
    x[:, in_features // 2] *= 3.0
    return x


def _time(fn, *a, **kw):
    # warmup (cudnn/cuBLAS plans, allocator pools), then time
    fn(*a, **kw)
    torch.cuda.synchronize() if DEVICE == "cuda" else None
    t0 = time.perf_counter()
    out = fn(*a, **kw)
    torch.cuda.synchronize() if DEVICE == "cuda" else None
    return out, (time.perf_counter() - t0) * 1000.0


RESULTS: list[tuple[str, str, float, float]] = []


def report(label, shape, old_ms, new_ms):
    RESULTS.append((label, shape, old_ms, new_ms))
    sp = f"{old_ms / new_ms:.2f}x" if new_ms > 0 else "inf"
    print(f"  {label:26s} {shape:16s} old {old_ms:9.1f} ms  new {new_ms:9.1f} ms  ({sp} faster)")


# ---------------------------------------------------------------- benches

def bench_gptq():
    print("GPTQ (block form + vectorized group scales)")
    for label, shape in [
        ("ffn_down", "4096x17408"),
        ("ffn_up", "17408x4096"),
        ("attn_out", "4096x4096"),
        ("recurrent", "4096x64"),
        ("lm_head", "248320x4096"),
    ]:
        out, in_ = int(shape.split("x")[0]), int(shape.split("x")[1])
        b = 1024
        w = _tensor(out, in_, seed=7)
        x = _calib(in_, b)
        if label == "lm_head" and DEVICE == "cuda" and torch.cuda.mem_get_info()[1] / 1e9 < 18:
            print("  lm_head: skipped (VRAM)")
            continue
        old_codes, old_ms = _time(_gptq_group_old, w.clone(), x, 4, 128)
        torch.cuda.empty_cache() if DEVICE == "cuda" else None
        new_codes, new_ms = _time(quantize_gptq.gptq_group, w.clone(), x, 4, 128)
        torch.cuda.empty_cache() if DEVICE == "cuda" else None
        # sanity: the block form reproduces the sequential result (near-identical codes)
        mismatch = (old_codes[0] != new_codes[0]).float().mean().item()
        assert mismatch < 0.02, f"block GPTQ diverged on {label}: {mismatch:.3f} of codes differ"
        report(label, shape, old_ms, new_ms)
    # group scales alone
    w = _tensor(4096, 17408, seed=8)
    _, old_ms = _time(_group_scales_old, w, 4, 128)
    _, new_ms = _time(quantize_gptq.group_scales, w, 4, 128)
    report("group_scales", "4096x17408", old_ms, new_ms)


def bench_svd():
    print("SVD (truncated randomized vs full, as used by lowrank_denoise/svdquant)")
    for label, shape in [("ffn_down", "4096x17408"), ("ffn_up", "17408x4096"), ("attn_out", "4096x4096")]:
        out, in_ = map(int, shape.split("x"))
        w = _tensor(out, in_, seed=9)
        q = 64
        if DEVICE == "cuda" and torch.cuda.mem_get_info()[1] / 1e9 < 12:
            print(f"  {label}: skipped (VRAM)"); continue
        _, old_ms = _time(torch.linalg.svd, w, False)
        torch.cuda.empty_cache() if DEVICE == "cuda" else None
        _, new_ms = _time(randomized_svd, w, q, 5, 6, 0)
        torch.cuda.empty_cache() if DEVICE == "cuda" else None
        report(label, f"full vs top-{q}", old_ms, new_ms)


def bench_vq():
    print("VQ codebook (shared k-means: early stop + sample fit)")
    w = _tensor(4096, 17408, seed=10)
    if DEVICE == "cuda" and torch.cuda.mem_get_info()[1] / 1e9 < 14:
        print("  ffn_down: skipped (VRAM)"); return
    _, old_ms = _time(_vq_codebook_old, w.clone(), 4, 256, 16)
    torch.cuda.empty_cache() if DEVICE == "cuda" else None
    _, new_ms = _time(quantize_vq.vq_codebook, w.clone(), 4, 256, 16)
    torch.cuda.empty_cache() if DEVICE == "cuda" else None
    report("vq_codebook", "4096x17408 sub4", old_ms, new_ms)


def bench_spinquant():
    print("SpinQuant (subsampled safeguard + block GPTQ)")
    out, in_ = 17408, 4096  # ffn_up-shaped
    w = _tensor(out, in_, seed=11)
    x = _calib(in_, 1024)
    if DEVICE == "cuda" and torch.cuda.mem_get_info()[1] / 1e9 < 14:
        print("  ffn_up: skipped (VRAM)"); return
    _, old_ms = _time(_spinquant_fit_old, w.clone(), x, 4, 128, 64, 1, 4, 0.01, 0.01, 0)
    torch.cuda.empty_cache() if DEVICE == "cuda" else None
    _, new_ms = _time(quantize_spinquant.spinquant_fit, w.clone(), x, 4, 128, 64, 1, 4, 0.01, 0.01, 0)
    torch.cuda.empty_cache() if DEVICE == "cuda" else None
    report("spinquant_fit", "17408x4096", old_ms, new_ms)


def bench_aqlm_refine():
    print("AQLM refine (row-banded output error)")
    out, in_ = 4096, 17408  # ffn_down-shaped
    w = _tensor(out, in_, seed=12)
    x = _calib(in_, 1024)
    n_codebooks, codebook_size, sub_size = 2, 256, 8
    nsub = in_ // sub_size
    codes = torch.randint(0, codebook_size, (out, nsub, n_codebooks), device=DEVICE)
    codebooks = _tensor(n_codebooks, codebook_size, sub_size, seed=13)
    if DEVICE == "cuda" and torch.cuda.mem_get_info()[1] / 1e9 < 14:
        print("  ffn_down: skipped (VRAM)"); return
    _, old_ms = _time(_aqlm_refine_old, codes, codebooks, w, x, 2, 1e-3)
    torch.cuda.empty_cache() if DEVICE == "cuda" else None
    _, new_ms = _time(quantize_aqlm.aqlm_refine, codes.clone(), codebooks.clone(), w, x, 2, 1e-3)
    torch.cuda.empty_cache() if DEVICE == "cuda" else None
    report("aqlm_refine", "4096x17408 sub8", old_ms, new_ms)


def bench_capture():
    print("Calibration capture (content-keyed LRU cache)")

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Linear(4096, 4096) for _ in range(48)])

        def forward(self, x):
            for layer in self.layers:
                x = torch.tanh(layer(x))
            return x

    model = Net().to(DEVICE)
    x = _calib(4096, 256)
    quant_grid.capture_linear_inputs(model, {"x": x})  # populate the content cache
    _, old_ms = _time(_capture_old, model, {"x": x})  # old behavior: full forward every time
    _, new_ms = _time(quant_grid.capture_linear_inputs, model, {"x": x})  # cache hit
    report("capture (cache hit)", "48 linears", old_ms, new_ms)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    DEVICE = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    if DEVICE == "cuda":
        torch.cuda.set_device(0)
        print(f"device: {torch.cuda.get_device_name(0)}")
    else:
        print("device: cpu (CPU timings are indicative only)")
    bench_gptq()
    bench_svd()
    bench_vq()
    bench_spinquant()
    bench_aqlm_refine()
    bench_capture()
    print("\nsummary (old/new):")
    for label, shape, o, n in RESULTS:
        print(f"  {label:26s} {shape:16s} {o / n:6.2f}x")
