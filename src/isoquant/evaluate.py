"""Evaluate a base model and its transformed (compressed) variants on perplexity and MMLU.

The tool frees the GPU by stopping the running llama.cpp model-manager (which holds the
large reference model, e.g. the Q3 27B), then loads each candidate *in-process* on the GPU,
scores it, unloads it, and moves to the next. When every candidate is done it restarts the
manager so the reference model is back in memory.

In-process means the candidates can be any registered technique (the int4/GPTQ/SVDQuant/VQ
substrates), not just GGUFs — which a served-only scorer cannot reach.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

import isoquant.techniques  # noqa: F401  # make the custom linear classes importable for torch.load of cached models
from isoquant.mcqa import build_prompt, load_benchmark
from isoquant.metrics.size import measure_size
from isoquant.registry import instantiate_technique
from isoquant.types import EvalContext

_LETTERS = "ABCD"

# Fixed reference passage for perplexity (same text for every candidate, so the number is a
# fair before/after of the transform rather than a corpus statistic).
_DEFAULT_PPL_TEXT = (
    "A language model assigns a probability to every possible continuation of a text. The "
    "perplexity of the model on a corpus is the geometric mean of the inverse probability "
    "that it assigns to the tokens actually observed in the text. Lower perplexity means the "
    "model is surprised less by the data and therefore fits it better. Quantization compresses "
    "the weights of a neural network by mapping many real values onto a small grid of "
    "representable codes. Per-group methods assign one scale per group of columns so that each "
    "group can use its own range, which reduces the error introduced by rounding. Calibration "
    "schemes such as GPTQ go further and adjust each weight using the input statistics of the "
    "layer, trading a small amount of time at quantization for a much lower reconstruction "
    "error. Incoherence methods rotate the weights and activations with a Hadamard matrix "
    "first, so that no single column carries a large outlier and the grid is used more evenly "
    "across the whole layer."
)

_CALIB_TEXT = (
    "Compression of deep networks studies how to store their weights with fewer bits while "
    "preserving their behavior. The central tradeoff is between the size of the saved model "
    "and the degradation of the outputs it produces. A good compression method keeps the "
    "errors small in the directions that matter most to the downstream task, and it adapts "
    "to the statistics of the data it was trained on."
)


# --------------------------------------------------------------------------- #
# llama.cpp server management (Windows)
# --------------------------------------------------------------------------- #


def _wmi_processes() -> list[dict[str, Any]]:
    """All llama-server.exe processes: [{pid, parent, cmd}]."""
    ps = (
        "Get-CimInstance Win32_Process -Filter \"Name='llama-server.exe'\" | "
        "ForEach-Object { [pscustomobject]@{ PID=$_.ProcessId; Parent=$_.ParentProcessId; "
        "Cmd=$_.CommandLine } } | ConvertTo-Json -Compress -Depth 3"
    )
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True
    ).stdout.strip()
    if not out:
        return []
    data = json.loads(out)
    if isinstance(data, dict):
        data = [data]
    return [{"pid": int(r["PID"]), "parent": int(r.get("Parent") or 0), "cmd": r["Cmd"]} for r in data]


def find_manager() -> dict[str, Any] | None:
    """The model-manager (a llama-server with --models-preset); it spawns the 27B child."""
    for r in _wmi_processes():
        if "--models-preset" in r["cmd"]:
            return r
    return None


def gpu_free_mb() -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True,
        ).stdout.strip()
        return int(out.splitlines()[0])
    except Exception:
        return None


def _poll(cond, timeout: float, interval: float = 1.5) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(interval)
    return cond()


def stop_manager(timeout: int = 180) -> tuple[bool, str]:
    """Force-kill the manager (and its 27B child); wait until VRAM is free. Returns (ok, cmd)."""
    mgr = find_manager()
    cmd = mgr["cmd"] if mgr else ""
    if not mgr:
        return True, cmd
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(mgr["pid"])], capture_output=True)

    def freed() -> bool:
        f = gpu_free_mb()
        return f is None or f > 15000  # ~23 GB model gone

    return _poll(freed, timeout), cmd


def start_manager(cmd: str, timeout: int = 300) -> bool:
    """Relaunch the manager; return once the reference model is back in VRAM."""
    if not cmd.strip():
        return True
    parts = cmd.strip().split()
    exe = parts[0].strip('"')
    args = [a for a in parts[1:] if a]
    subprocess.Popen([exe] + args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def busy() -> bool:
        if not any(True for _ in _wmi_processes()):
            return False
        f = gpu_free_mb()
        return f is not None and f < 15000  # 27B reloaded -> GPU busy again

    return _poll(busy, timeout, interval=3.0)


# --------------------------------------------------------------------------- #
# In-process scoring
# --------------------------------------------------------------------------- #


def letter_ids(tokenizer) -> list[int]:
    ids: list[int] = []
    for L in _LETTERS:
        enc = tokenizer.encode(L, add_special_tokens=False)
        if len(enc) == 1:
            ids.append(enc[0])
        else:  # letter only encodes cleanly after a space/newline
            ids.append(tokenizer.encode(" " + L, add_special_tokens=False)[-1])
    return ids


def eval_perplexity(model, tokenizer, text: str, device: str, seq_len: int = 1024) -> float:
    ids = tokenizer(text, add_special_tokens=False).input_ids[:seq_len]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = model(input_ids=x).logits.float()
    shift_logits = logits[:, :-1, :].reshape(-1, logits.size(-1))
    shift_target = x[0, 1:]
    loss = F.cross_entropy(shift_logits, shift_target)
    return float(torch.exp(loss).item())


def eval_perplexity_window(
    model, tokenizer, text: str, device: str, block_size: int = 2048, max_tokens: int | None = None
) -> float:
    """Sliding-window perplexity over a (possibly long) corpus.

    Tokenize once, then score in blocks of `block_size` tokens. For each block the preceding
    `block_size` tokens are prepended as context so tokens at a block boundary still see what
    came before (no boundary artifact). Perplexity = exp(total_nll / total_scored_tokens).
    The very first token has no context and is not scored.
    """
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if max_tokens is not None:
        ids = ids[:max_tokens]
    n = len(ids)
    if n < 2:
        return float("inf")
    total_nll = torch.zeros((), device=device)
    total_tokens = 0
    for start in range(0, n, block_size):
        ctx_start = max(0, start - block_size)
        seq = ids[ctx_start : start + block_size]
        ctx_len = start - ctx_start
        x = torch.tensor([seq], dtype=torch.long, device=device)
        with torch.no_grad():
            logits = model(input_ids=x).logits[:, :-1, :].float()  # logits[t] predicts seq[t+1]
        block_len = min(block_size, n - start)
        first = max(1, ctx_len)  # drop seq[0] (no context) for the first block
        last = ctx_len + block_len - 1
        if last < first:
            continue
        score_logits = logits[0, first - 1 : last, :]
        score_target = torch.tensor(ids[ctx_start + first : ctx_start + last + 1], dtype=torch.long, device=device)
        total_nll = total_nll + F.cross_entropy(score_logits, score_target, reduction="sum")
        total_tokens += last - first + 1
    if total_tokens == 0:
        return float("inf")
    return float(math.exp(total_nll.item() / total_tokens))


def _load_ppl_text(args) -> tuple[str, str]:
    """Return (text, source_label): --ppl-text > --ppl-corpus wikitext2 > builtin passage."""
    if args.ppl_text:
        return Path(args.ppl_text).read_text(encoding="utf-8"), f"text:{args.ppl_text}"
    if args.ppl_corpus == "wikitext2":
        p = Path(args.ppl_wikitext)
        if not p.exists():
            raise FileNotFoundError(
                f"WikiText-2 test set not found at {p}. Fetch it or pass --ppl-wikitext PATH."
            )
        return p.read_text(encoding="utf-8"), f"wikitext2:{p}"
    return _DEFAULT_PPL_TEXT, "builtin"


def eval_mmlu(model, tokenizer, questions: list[dict], device: str, batch: int = 32, max_len: int = 256) -> dict[str, Any]:
    """In-process multiple-choice scoring by answer-letter log-likelihood (argmax over A-D)."""
    tokenizer.padding_side = "right"
    lids = letter_ids(tokenizer)
    correct = 0
    per_domain: dict[str, list[int]] = {}
    n = len(questions)
    for i in range(0, n, batch):
        b = questions[i : i + batch]
        enc = tokenizer(
            [build_prompt(q) for q in b],
            return_tensors="pt", padding=True, truncation=True, max_length=max_len,
        )
        ids = enc["input_ids"].to(device)
        attn = enc["attention_mask"].to(device)
        with torch.no_grad():
            logits = model(input_ids=ids, attention_mask=attn).logits
        last = attn.sum(1) - 1
        row = torch.arange(len(b), device=device)
        logp = F.log_softmax(logits[row, last, :].float(), dim=-1)
        for j, q in enumerate(b):
            s = [logp[j, lid].item() for lid in lids]
            choice = _LETTERS[max(range(4), key=lambda k: s[k])]
            ok = choice == q["answer"]
            correct += int(ok)
            d = str(q.get("domain", "general"))
            bucket = per_domain.setdefault(d, [0, 0])
            bucket[0] += int(ok)
            bucket[1] += 1
    acc = correct / n if n else None
    return {
        "accuracy": acc,
        "correct": correct,
        "n": n,
        "per_domain": {d: c / t for d, (c, t) in per_domain.items() if t},
    }


# --------------------------------------------------------------------------- #
# Candidate construction
# --------------------------------------------------------------------------- #


@dataclass
class Candidate:
    label: str
    spec: dict[str, Any] | None  # None -> untransformed bf16 baseline


_CACHE_VERSION = 1  # bump to invalidate the transform cache when the substrate changes


def _cache_filename(model_name: str, spec: dict[str, Any] | None, seed: int) -> str:
    """Deterministic cache filename from model + full spec + seed + substrate version."""
    base = "bf16" if spec is None else json.dumps(spec, sort_keys=True)
    h = hashlib.sha1(f"v{_CACHE_VERSION}|{model_name}|{base}|seed={seed}".encode()).hexdigest()[:12]
    tech = "bf16" if spec is None else spec["name"]
    return f"{tech}_{h}.pt"


def _specs(protect_recurrent: bool, protect_output_gate: bool, vq_iters: int = 40, vq_sub_size: int = 4) -> dict[str, dict | None]:
    """Per-candidate technique specs. Each gets only its own valid constructor params
    (GPTQ/SVDQuant/AWQ take bits/group_size; VQ takes sub_size/codebook_size; only
    GPTQ/SVDQuant/VQ take hadamard_block; AWQ does not)."""
    pr, pog = protect_recurrent, protect_output_gate
    return {
        "bf16": None,
        "quantize_dynamic": {"name": "quantize_dynamic", "dtype": "qint8"},
        "quantize_int8": {"name": "quantize_int8", "group_size": 128},
        "quantize_gptq": {
            "name": "quantize_gptq", "bits": 4, "group_size": 128, "hadamard_block": 128,
            "protect_recurrent": pr, "protect_output_gate": pog,
        },
        "svdquant": {
            "name": "svdquant", "bits": 4, "group_size": 128, "rank": 16, "hadamard_block": 128,
            "protect_recurrent": pr, "protect_output_gate": pog,
        },
        "quantize_vq": {
            "name": "quantize_vq", "sub_size": vq_sub_size, "codebook_size": 256, "iters": vq_iters, "seed": 0,
            "hadamard_block": 128, "protect_recurrent": pr, "protect_output_gate": pog,
        },
        "quantize_awq": {
            "name": "quantize_awq", "bits": 4, "group_size": 128, "alpha": 0.7,
            "protect_recurrent": pr, "protect_output_gate": pog,
        },
        # AQLM: additive vector quantization, 2 bits/weight on non-recurrent linears.
        "quantize_aqlm": {
            "name": "quantize_aqlm", "sub_size": 8, "n_codebooks": 2, "codebook_size": 256,
            "iters": vq_iters, "hadamard_block": 128,
            "protect_recurrent": pr, "protect_output_gate": pog,
        },
        # AWQ + GPTQ error compensation (the fix for the sub-4-bit AWQ anomaly).
        "quantize_awq2": {
            "name": "quantize_awq2", "bits": 4, "group_size": 128, "alpha": 0.7,
            "protect_recurrent": pr, "protect_output_gate": pog,
        },
        # SpinQuant: learned per-layer rotations + GPTQ (weight-only; never worse than GPTQ).
        "quantize_spinquant": {
            "name": "quantize_spinquant", "bits": 4, "group_size": 128, "block": 64,
            "iters": 2, "inner": 16, "lr": 0.01, "protect_recurrent": pr, "protect_output_gate": pog,
        },
        # Official GGUF references (dequantized in-process, scored by the same GPU eval).
        "gguf_q8_0": {
            "name": "gguf_load",
            "path": r"C:\Users\realu\AppData\Local\local-llm\llama-runtime\models\Qwen3.5-0.8B-Q8_0.gguf",
        },
        "gguf_bf16": {
            "name": "gguf_load",
            "path": r"C:\Users\realu\AppData\Local\local-llm\llama-runtime\models\Qwen3.5-0.8B-BF16.gguf",
        },
    }


def _load_base(model_name: str, device: str) -> torch.nn.Module:
    from transformers import Qwen3_5ForCausalLM

    return Qwen3_5ForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).to(device).eval()


def _make_ctx(tokenizer, model_name: str, device: str, seed: int, seq_len: int = 256, batch: int = 4, transform_safety_gb: float = 0.5) -> EvalContext:
    ids = tokenizer(_CALIB_TEXT, add_special_tokens=False).input_ids[:seq_len]
    example = {"input_ids": torch.stack([torch.tensor(ids)] * batch).to(device)}
    return EvalContext(
        device=device, seed=seed, batch_size=batch, example_inputs=example,
        model_name=model_name, trust_remote_code=False, transform_safety_gb=transform_safety_gb,
    )


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #


def _fmt(x: float | None, nd: int = 4) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def _save_results(out: Path, model: str, meta: dict, rows: list) -> None:
    """Persist the run to <out>.json (data) and <out>.md (readable table), best-to-worst by ppl."""
    rows = sorted(rows, key=lambda r: r["ppl"])  # ascending ppl = best quality first
    json_path = out.with_suffix(".json")
    md_path = out.with_suffix(".md")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps({"model": model, "eval": meta, "results": rows}, indent=2), encoding="utf-8")
    lines = [f"# {model} — quantization results", ""]
    lines.append(
        f"ppl: `{meta['ppl_corpus']}` ({meta['ppl_chars']:,} chars, block {meta['ppl_block']}) · "
        f"MMLU: {meta['mmlu_questions']} q · device `{meta['device']}` · "
        f"protect_recurrent={meta['protect_recurrent']} protect_output_gate={meta['protect_output_gate']} · "
        f"rows sorted best→worst by ppl\n"
    )
    lines.append("| Candidate | Technique | Size (MB) | ppl | MMLU | MMLU acc |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for r in rows:
        mmlu = f"{r['mmlu_correct']}/{r['mmlu_n']}" if r["mmlu_n"] else "skipped"
        acc = f"{r['mmlu_acc'] * 100:.2f}%" if r["mmlu_acc"] is not None else "n/a"
        lines.append(f"| {r['candidate']} | {r['technique']} | {r['size_mb']} | {r['ppl']:.3f} | {mmlu} | {acc} |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[eval] saved -> {json_path.name}, {md_path.name}")


def run_evaluate(args) -> int:
    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("ERROR: --device cuda requested but CUDA is not available", file=sys.stderr)
        return 2
    specs = _specs(args.protect_recurrent, args.protect_output_gate, args.vq_iters, args.vq_sub_size)
    unknown = [c for c in args.candidates if c not in specs]
    if unknown:
        print(f"ERROR: unknown candidates {unknown}; known: {sorted(specs)}", file=sys.stderr)
        return 2
    labels = {
        "bf16": "before (bf16)",
        "quantize_dynamic": "after: int8 dynamic",
        "quantize_int8": "after: int8 weight-only",
        "quantize_gptq": "after: gptq int4",
        "svdquant": "after: svdquant",
        "quantize_vq": "after: vq",
        "quantize_awq": "after: awq",
        "quantize_awq2": "after: awq+ (awq + gptq comp.)",
        "quantize_aqlm": "after: aqlm vq",
        "quantize_spinquant": "after: spinquant",
        "gguf_q8_0": "ref: Q8_0 (official GGUF)",
        "gguf_bf16": "ref: BF16 (official GGUF)",
    }
    candidates = [Candidate(labels[c], specs[c]) for c in args.candidates]

    print(f"[eval] device={device} candidates={[c.label for c in candidates]}")
    print(f"[eval] protect_recurrent={args.protect_recurrent} protect_output_gate={args.protect_output_gate}")

    if args.dry_run:
        mgr = find_manager()
        print(f"[eval] DRY RUN — manager={mgr['pid'] if mgr else None}, candidates={len(candidates)}; no changes made")
        return 0

    # 1) free the GPU by stopping the manager (and its 27B child)
    gpu_before = gpu_free_mb()
    out_dir = Path(args.cache_dir).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    server_cmd = ""
    stopped = False
    abort_msg: str | None = None
    gpu_after_stop = gpu_free_mb()

    try:
        if args.no_server:
            pass
        else:
            mgr = find_manager()
            if not mgr:
                abort_msg = "no llama.cpp model-manager found to stop (use --no-server if the GPU is already free)"
            else:
                server_cmd = mgr["cmd"]
                # Recovery file: written before we kill anything, so the reference model is
                # always restartable even if this run crashes before it can restore it.
                (out_dir / "server_state.json").write_text(
                    json.dumps({"cmd": server_cmd, "stopped_at": datetime.now(timezone.utc).isoformat()}, indent=2),
                    encoding="utf-8",
                )
                stopped = True
                stopped_ok, _ = stop_manager(timeout=args.stop_timeout)
                if not stopped_ok:
                    abort_msg = (
                        "GPU was not freed after stopping the manager (the reference model respawns, "
                        "or another process holds the VRAM). Aborting to avoid an OOM. Free the VRAM "
                        "first (stop the reference-model stack) and re-run with --no-server."
                    )
        gpu_after_stop = gpu_free_mb()
        print(f"[eval] GPU free: before={gpu_before} after_stop={gpu_after_stop} MB")

        if abort_msg is None:
            # 2) shared resources
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(args.model)
            questions = load_benchmark()
            ppl_text, ppl_source = _load_ppl_text(args)
            print(f"[eval] ppl corpus: {ppl_source}  ({len(ppl_text)} chars, cap={args.ppl_tokens or 'full'}, block={args.ppl_block})")
            cache_dir = Path(args.cache_dir)
            rows = []
            for cand in candidates:
                print(f"[eval] === {cand.label} ({cand.spec['name'] if cand.spec else 'bf16 baseline'}) ===")
                cache_path = (
                    cache_dir / _cache_filename(args.model, cand.spec, args.seed)
                    if not args.no_cache else None
                )
                if cache_path is not None and cache_path.exists():
                    print(f"[eval]   cache hit  {cache_path.name}")
                    model = torch.load(cache_path, map_location=device, weights_only=False)
                else:
                    model = _load_base(args.model, device)
                    if cand.spec is not None:
                        ctx = _make_ctx(tokenizer, args.model, device, args.seed, transform_safety_gb=args.transform_safety_gb)
                        model = instantiate_technique(cand.spec).apply(model, ctx)
                    if cache_path is not None:
                        cache_dir.mkdir(parents=True, exist_ok=True)
                        torch.save(model, cache_path)
                        print(f"[eval]   cached -> {cache_path.name}  ({cache_path.stat().st_size/1e6:.0f} MB)")
                model = model.to(device).eval()
                size = measure_size(model)
                if cand.spec and cand.spec.get("name") == "gguf_load":
                    size = {"state_dict_bytes": os.path.getsize(cand.spec["path"])}  # deployable GGUF footprint
                ppl = eval_perplexity_window(model, tokenizer, ppl_text, device, block_size=args.ppl_block, max_tokens=args.ppl_tokens)
                mmlu = None
                if not args.ppl_only:
                    qs = questions[: args.mmlu_subset] if args.mmlu_subset else questions
                    mmlu = eval_mmlu(model, tokenizer, qs, device, batch=args.mmlu_batch)
                if mmlu:
                    print(f"[eval]   size={size['state_dict_bytes']/1e6:.0f} MB  ppl={ppl:.3f}  mmlu={_fmt(mmlu['accuracy'])} ({mmlu['correct']}/{mmlu['n']})")
                else:
                    print(f"[eval]   size={size['state_dict_bytes']/1e6:.0f} MB  ppl={ppl:.3f}  mmlu=skipped")
                rows.append({
                    "candidate": cand.label,
                    "technique": cand.spec["name"] if cand.spec else "bf16 baseline",
                    "size_mb": round(size["state_dict_bytes"] / 1e6),
                    "ppl": round(ppl, 3),
                    "mmlu_correct": mmlu["correct"] if mmlu else None,
                    "mmlu_n": mmlu["n"] if mmlu else None,
                    "mmlu_acc": round(mmlu["accuracy"], 4) if mmlu else None,
                })
                del model
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()
            if rows and args.out:
                meta = {
                    "ppl_corpus": ppl_source,
                    "ppl_chars": len(ppl_text),
                    "ppl_block": args.ppl_block,
                    "mmlu_questions": len(questions),
                    "device": device,
                    "protect_recurrent": args.protect_recurrent,
                    "protect_output_gate": args.protect_output_gate,
                    "vq_sub_size": args.vq_sub_size,
                }
                _save_results(Path(args.out), args.model, meta, rows)
    finally:
        # 3) always restore the reference model we stopped
        if stopped:
            print("[eval] restoring reference model ...")
            try:
                start_manager(server_cmd, timeout=args.start_timeout)
            except Exception as exc:  # noqa: BLE001 — never let a restart error hide results
                print(f"[eval] ERROR restoring reference model: {exc}\n  restart manually:\n  {server_cmd}", file=sys.stderr)
    gpu_after_restart = gpu_free_mb()

    if abort_msg is not None:
        print(f"[eval] ABORTED: {abort_msg}", file=sys.stderr)
        print(f"[eval] reference model {'restored' if stopped else 'untouched'}; GPU free now {gpu_after_restart} MB")
        return 1

    print(f"[eval] done — {len(candidates)} candidate(s) scored; GPU free now {gpu_after_restart} MB")
    return 0
