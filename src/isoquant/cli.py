from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from isoquant import __version__
from isoquant.agent.planner import AgenticPlanner
from isoquant.agent.profile import RoleProfile, aggregate_roles, profile_model
from isoquant.compare import format_table, load_results, pareto_front, render_markdown
from isoquant.config import load_config
from isoquant.hardware import capture_hardware, capture_versions
from isoquant.registry import list_tasks, list_techniques
from isoquant.runner import _task_from_config, run_experiment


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

    plan_p = sub.add_parser(
        "agentic-plan",
        help="Ask a served LLM to plan mixed precision from a weight profile",
    )
    plan_p.add_argument("--config", type=Path, help="Experiment YAML (provides the task to profile)")
    plan_p.add_argument("--profile", type=Path, help="JSON list of role profiles (skip building the model)")
    plan_p.add_argument("--out", type=Path, default=Path("results/agentic_plan.json"), help="Where to write the plan JSON")
    plan_p.add_argument("--budget", type=float, default=0.15, help="Max fraction of linear params at int8")
    plan_p.add_argument("--model", type=str, default="", help="Served agent model id")
    plan_p.add_argument("--base-url", type=str, default="", help="llama-server base URL")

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
    if args.cmd == "agentic-plan":
        return _agentic_plan(args)
    return 1


def _agent_settings(args: argparse.Namespace) -> tuple[dict[str, Any], list[RoleProfile], set[str]]:
    cfg: dict[str, Any] = {}
    if args.config is not None:
        cfg = load_config(args.config)
    technique = next((t for t in cfg.get("techniques", []) if isinstance(t, dict)), {})
    base_url = args.base_url or technique.get("agent_base_url") or "http://127.0.0.1:8080"
    model = args.model or technique.get("agent_model") or ""
    budget = args.budget if args.budget is not None else float(technique.get("int8_budget_frac", 0.15))
    settings = {
        "base_url": base_url,
        "model": model,
        "int8_budget_frac": budget,
        "max_tokens": int(technique.get("max_tokens", 1024)),
        "temperature": float(technique.get("temperature", 0.0)),
    }
    if args.profile is not None:
        rows = json.loads(args.profile.read_text(encoding="utf-8"))
        return settings, [RoleProfile(**row) for row in rows], set()
    if args.config is None:
        raise ValueError("agentic-plan needs --config or --profile")
    model_module = _task_from_config(cfg).build_model()
    profiles = profile_model(model_module)
    return settings, aggregate_roles(profiles), {p.name for p in profiles}


def _agentic_plan(args: argparse.Namespace) -> int:
    settings, roles, tensor_names = _agent_settings(args)
    planner = AgenticPlanner(
        base_url=settings["base_url"],
        model=settings["model"],
        int8_budget_frac=settings["int8_budget_frac"],
        max_tokens=settings["max_tokens"],
        temperature=settings["temperature"],
    )
    plan = planner.plan(roles, tensor_names)
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan.to_dict(), indent=2), encoding="utf-8")
    print(f"agent: {settings['base_url']} / {settings['model'] or '(not set)'}")
    print(f"source: {plan.source}")
    if plan.note:
        print(f"note: {plan.note}")
    print(f"policy: {plan.policy}")
    for role, bits in plan.role_bits.items():
        print(f"  {role}: {bits}")
    for decision in plan.overrides:
        print(f"  override {decision.tensor}: {decision.bits} ({decision.rationale})")
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
