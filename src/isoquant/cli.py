from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from isoquant import __version__
from isoquant.compare import format_table, load_results, pareto_front, render_markdown
from isoquant.config import load_config
from isoquant.hardware import capture_hardware, capture_versions
from isoquant.registry import list_tasks, list_techniques
from isoquant.runner import run_experiment


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="isoquant",
        description="Research LLM transformations (compression and/or editing) and compare them on intelligence density.",
    )
    parser.add_argument("--version", action="version", version=f"isoquant {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="Run an experiment YAML")
    run_p.add_argument("config", type=Path, help="Path to experiment YAML")

    cmp_p = sub.add_parser("compare", help="Compare saved result JSON files")
    cmp_p.add_argument("path", type=Path, help="Result file or directory")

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
