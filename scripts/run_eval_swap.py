r"""Swap the agent model out of VRAM, run isoquant transforms + evaluation on the freed 4090,
store the results, then put the agent model back.

The agent model is the 27B GGUF served by the llama.cpp model-manager
(``llama-server --models-preset ...``; models.ini has ``load-on-startup = on`` for it).
This script reuses the same stop/start primitives as ``isoquant evaluate``
(``isoquant.evaluate.find_manager / stop_manager / start_manager``), then runs
``isoquant evaluate --no-server`` so the two never fight over the server.

Usage (venv python; repo root is auto-detected, cwd does not matter):
    .venv\Scripts\python scripts\run_eval_swap.py
    .venv\Scripts\python scripts\run_eval_swap.py --ppl-only
    .venv\Scripts\python scripts\run_eval_swap.py --candidates bf16,quantize_gptq,svdquant
    .venv\Scripts\python scripts\run_eval_swap.py --keep-stopped

What happens:
  1. The manager's exact command line is saved to results/evaluate/agent_server_state.json,
     then the manager process tree is killed and the script waits until VRAM is actually free.
  2. Transforms + perplexity + MMLU run in-process on the 4090; results are stored to
     results/evaluate/run-<timestamp>.json / .md (transform cache: results/evaluate/cache).
  3. The manager is relaunched with the saved command line and the script waits until the
     agent model is back in VRAM and the server answers /health.

If you launch this from the agent itself (opencode), launch it detached (Start-Process):
the agent's session is down for the whole run and reconnects after the restore.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from isoquant.evaluate import find_manager, gpu_free_mb, start_manager, stop_manager

EVAL_DIR = ROOT / "results" / "evaluate"
STATE_FILE = EVAL_DIR / "agent_server_state.json"
CACHE_DIR = EVAL_DIR / "cache"
WIKITEXT = ROOT / "results" / "data" / "wikitext2_test.txt"
ALL_CANDIDATES = (
    "bf16,gguf_q8_0,gguf_bf16,quantize_dynamic,quantize_int8,quantize_gptq,svdquant,"
    "quantize_awq,quantize_awq2,quantize_aqlm,quantize_vq,quantize_spinquant"
)


def _probe(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=3) as r:
            return r.status == 200
    except OSError:
        return False


def http_ok(url: str, timeout: float = 90.0, interval: float = 2.0) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if _probe(url):
            return True
        time.sleep(interval)
    return _probe(url)


def server_port(cmd: str) -> int:
    parts = cmd.split()
    for i, a in enumerate(parts):
        if a == "--port" and i + 1 < len(parts):
            try:
                return int(parts[i + 1])
            except ValueError:
                pass
    return 8080


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--candidates", default=ALL_CANDIDATES, help="comma list of technique names")
    ap.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None, help="results prefix (default: results/evaluate/run-<timestamp>)")
    ap.add_argument("--ppl-only", action="store_true", help="skip MMLU, perplexity only (faster)")
    ap.add_argument("--mmlu-subset", type=int, default=None, help="only the first N MMLU questions")
    ap.add_argument("--mmlu-batch", type=int, default=64)
    ap.add_argument("--no-cache", action="store_true", help="force re-transform even if a cached .pt exists")
    ap.add_argument("--keep-stopped", action="store_true", help="leave the agent model out of VRAM after the run")
    ap.add_argument("--stop-timeout", type=int, default=180, help="seconds to wait for VRAM to free after the kill")
    ap.add_argument("--start-timeout", type=int, default=600, help="seconds to wait for the model to reload")
    ap.add_argument("--dry-run", action="store_true", help="show what would happen; change nothing")
    args = ap.parse_args()

    now = datetime.now(timezone.utc).astimezone()  # local time, tz-aware
    out_prefix = args.out or str(EVAL_DIR / f"run-{now:%Y%m%d-%H%M%S}")
    free_before = gpu_free_mb()
    print(f"[swap] GPU free before: {free_before} MB")
    print(f"[swap] candidates: {args.candidates}")
    print(f"[swap] results -> {out_prefix}.json / .md")

    mgr = find_manager()
    state: dict | None = None

    if args.dry_run:
        print(f"[swap] DRY RUN — manager={'pid ' + str(mgr['pid']) if mgr else 'not found'}; no changes made")
        return 0

    # 1) save the manager command, stop the agent stack, wait for VRAM
    if mgr is None:
        if free_before is not None and free_before < 15000:
            print("ERROR: no model-manager to stop and the GPU is not free; refusing to risk an OOM.", file=sys.stderr)
            return 1
        print("[swap] no model-manager running; continuing with the GPU as-is")
    else:
        state = {"cmd": mgr["cmd"], "pid": mgr["pid"], "stopped_at": datetime.now(timezone.utc).isoformat()}
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")
        print(f"[swap] saved manager command -> {STATE_FILE}")
        print(f"[swap] stopping model-manager pid={mgr['pid']} (agent model leaves VRAM) ...")
        ok, _ = stop_manager(timeout=args.stop_timeout)
        if not ok:
            print("ERROR: GPU was not freed after stopping the manager (respawned, or another process holds VRAM).", file=sys.stderr)
            return 1
        print(f"[swap] agent model unloaded; GPU free: {gpu_free_mb()} MB")

    # 2) transforms + evaluation in-process on the freed GPU
    eval_cmd = [
        sys.executable, "-m", "isoquant", "evaluate",
        "--model", args.model,
        "--candidates", args.candidates,
        "--device", args.device,
        "--no-server",
        "--cache-dir", str(CACHE_DIR),
        "--out", out_prefix,
        "--mmlu-batch", str(args.mmlu_batch),
        "--ppl-corpus", "wikitext2",
        "--ppl-wikitext", str(WIKITEXT),
    ]
    if args.ppl_only:
        eval_cmd.append("--ppl-only")
    if args.mmlu_subset:
        eval_cmd += ["--mmlu-subset", str(args.mmlu_subset)]
    if args.no_cache:
        eval_cmd.append("--no-cache")

    rc = 1
    try:
        t0 = time.time()
        print(f"[swap] running: {' '.join(eval_cmd)}")
        proc = subprocess.run(eval_cmd, cwd=ROOT, check=False)
        rc = proc.returncode
        print(f"[swap] evaluation done rc={rc} after {(time.time() - t0) / 60:.1f} min")
    except KeyboardInterrupt:
        rc = 130
        print("[swap] interrupted", file=sys.stderr)
    finally:
        # 3) always restore the agent model (unless asked to leave it stopped)
        if state is None:
            pass
        elif args.keep_stopped:
            print("[swap] --keep-stopped: leaving the agent model out of VRAM")
        else:
            print("[swap] restoring agent model ...")
            ok = start_manager(state["cmd"], timeout=args.start_timeout)
            if not ok:
                print(f"ERROR: agent model did not return to VRAM; restart manually:\n  {state['cmd']}", file=sys.stderr)
                if rc == 0:
                    rc = 1
            else:
                port = server_port(state["cmd"])
                if http_ok(f"http://127.0.0.1:{port}/health"):
                    print(f"[swap] agent model restored (server healthy on :{port})")
                else:
                    print(f"WARNING: model is back in VRAM but /health on :{port} did not answer; check the server manually", file=sys.stderr)

    print(f"[swap] final: GPU free {gpu_free_mb()} MB; results in {out_prefix}.json / .md")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
