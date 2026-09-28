from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from isoquant import __version__
from isoquant.compare import format_table, load_results, pareto_front, render_markdown
from isoquant.config import load_comparison_config, load_config
from isoquant.hardware import capture_hardware, capture_versions
from isoquant.registry import list_tasks, list_techniques
from isoquant.runner import run_experiment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="isoquant",
        description="Research LLM transformations (compression and/or editing) and compare them on the intelligence/size Pareto frontier.",
    )
    parser.add_argument("--version", action="version", version=f"isoquant {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="Run an experiment YAML")
    run_p.add_argument("config", type=Path, help="Path to experiment YAML")

    cmp_p = sub.add_parser("compare", help="Compare saved result JSON files")
    cmp_p.add_argument("path", type=Path, help="Result file or directory")

    cc_p = sub.add_parser(
        "compare-candidates",
        help="Score candidate GGUFs against the locked reference (spawns a benchmark server per candidate)",
    )
    cc_p.add_argument("config", type=Path, help="Path to compare-candidates YAML")

    ev_p = sub.add_parser(
        "evaluate",
        help="Evaluate base + transformed models on perplexity + MMLU (stops/restarts the 27B server)",
    )
    ev_p.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    ev_p.add_argument(
        "--candidates",
        default="bf16,quantize_gptq,svdquant,quantize_vq,quantize_awq",
        help="Comma list: bf16,quantize_gptq,svdquant,quantize_vq,quantize_awq",
    )
    ev_p.add_argument("--device", default="cuda:0")
    ev_p.add_argument("--seed", type=int, default=7)
    ev_p.add_argument("--mmlu-batch", type=int, default=64)
    ev_p.add_argument("--vq-iters", type=int, default=40, help="VQ KMeans iterations (lower = faster, e.g. 15)")
    ev_p.add_argument("--vq-sub-size", type=int, default=2, help="VQ sub-vector size: 2=4-bit (default), 4=2-bit. 2-bit is below the 0.8B delta-net floor (ppl ~2100) — probe with --vq-sub-size 4")
    ev_p.add_argument("--ppl-only", action="store_true", help="skip MMLU, run perplexity only (fast)")
    ev_p.add_argument("--mmlu-subset", type=int, default=None, help="only run the first N MMLU questions")
    ev_p.add_argument("--no-cache", action="store_true", help="do not load or save transform checkpoints (always re-transform)")
    ev_p.add_argument("--transform-safety-gb", type=float, default=0.5, help="VRAM safety margin for the fresh per-layer transform budget check (default 0.5 GB)")
    ev_p.add_argument("--cache-dir", default="results/evaluate/cache", help="directory for cached transformed models")
    ev_p.add_argument("--out", default="results/evaluate/results", help="write results to <out>.json and <out>.md (pass empty string to disable)")
    ev_p.add_argument("--ppl-text", default=None, help="Path to perplexity reference text (overrides --ppl-corpus)")
    ev_p.add_argument("--ppl-corpus", default="wikitext2", choices=["wikitext2", "builtin"], help="ppl source: wikitext2 (sliding window) or builtin passage")
    ev_p.add_argument("--ppl-wikitext", default="results/data/wikitext2_test.txt", help="WikiText-2 test text path (for --ppl-corpus wikitext2)")
    ev_p.add_argument("--ppl-tokens", type=int, default=None, help="cap ppl tokens for fast iteration (default: full corpus)")
    ev_p.add_argument("--ppl-block", type=int, default=2048, help="sliding-window block size in tokens (default: 2048)")
    ev_p.add_argument("--protect-recurrent", action="store_true", help="keep recurrence/lm_head at int8 (default: true 4-bit)")
    ev_p.add_argument("--protect-output-gate", action="store_true")
    ev_p.add_argument("--no-server", action="store_true", help="do not stop/restart the 27B manager (assume GPU free)")
    ev_p.add_argument("--dry-run", action="store_true")
    ev_p.add_argument("--stop-timeout", type=int, default=180)
    ev_p.add_argument("--start-timeout", type=int, default=300)

    sub.add_parser("list", help="List registered techniques and tasks")
    sub.add_parser("doctor", help="Show hardware and optional dependency versions")

    args = parser.parse_args(argv)

    if args.cmd == "run":
        cfg = load_config(args.config)
        run_experiment(cfg)
        return 0
    if args.cmd == "compare":
        results = load_results(args.path)
        if not results:
            print("No results found", file=sys.stderr)
            return 1
        print(format_table(results))
        front = pareto_front(results, x_key="metrics.state_dict_bytes")
        print("\nPareto front:", ", ".join(r.get("technique", "?") for r in front) or "(none)")
        md = render_markdown(results, results[0].get("experiment", "compare"))
        out = Path(args.path) / "compare.md" if Path(args.path).is_dir() else Path(args.path).with_suffix(".md")
        out.write_text(md, encoding="utf-8")
        print(f"Wrote {out}")
        return 0
    if args.cmd == "compare-candidates":
        from isoquant.candidates import run_candidate_comparison

        cfg = load_comparison_config(args.config)
        run_candidate_comparison(cfg)
        return 0
    if args.cmd == "evaluate":
        from isoquant.evaluate import run_evaluate

        args.candidates = [c.strip() for c in args.candidates.split(",") if c.strip()]
        return run_evaluate(args)
    if args.cmd == "list":
        print("Techniques:")
        for name in list_techniques():
            print(f"  - {name}")
        print("Tasks:")
        for name in list_tasks():
            print(f"  - {name}")
        return 0
    if args.cmd == "doctor":
        payload = {"hardware": capture_hardware(), "versions": capture_versions()}
        print(json.dumps(payload, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
