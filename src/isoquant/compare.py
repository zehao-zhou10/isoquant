from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_results(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if path.is_dir():
        files = sorted(path.glob("*.json"))
        files = [f for f in files if f.name != "summary.json"]
        results: list[dict[str, Any]] = []
        for file in files:
            data = json.loads(file.read_text(encoding="utf-8"))
            if isinstance(data, list):
                results.extend(data)
            else:
                results.append(data)
        return results
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, list) else [data]


def pareto_front(
    results: list[dict[str, Any]],
    x_key: str = "metrics.dense_fp32_bytes",
    y_key: str = "metrics.quality_score",
    minimize_x: bool = True,
    maximize_y: bool = True,
) -> list[dict[str, Any]]:
    def _lookup(row: dict[str, Any], dotted: str) -> float | None:
        cur: Any = row
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return None
            cur = cur[part]
        try:
            return float(cur)
        except (TypeError, ValueError):
            return None

    scored: list[tuple[float, float, dict[str, Any]]] = []
    for row in results:
        x = _lookup(row, x_key)
        y = _lookup(row, y_key)
        if x is None or y is None:
            continue
        scored.append((x, y, row))
    scored.sort(key=lambda t: t[0], reverse=not minimize_x)
    front: list[dict[str, Any]] = []
    best_y: float | None = None
    for x, y, row in scored:
        better = best_y is None or (y > best_y if maximize_y else y < best_y)
        if better:
            front.append(row)
            best_y = y
    return front


def _find_baseline(results: list[dict[str, Any]]) -> dict[str, Any] | None:
    for row in results:
        params = row.get("technique_params") or {}
        if params.get("role") == "reference":
            return row
    for row in results:
        params = row.get("technique_params") or {}
        if params.get("role") == "original":
            return row
    for row in results:
        if row.get("technique") == "identity":
            return row
    return results[0] if results else None


def _find_original(results: list[dict[str, Any]]) -> dict[str, Any] | None:
    return _find_baseline(results)


def _density(row: dict[str, Any]) -> float | None:
    """Intelligence density vs the reference = `quality_ret × ratio`.

    > 1.0 means the candidate is denser than the reference (more intelligence per
    byte), achievable by being smaller, smarter, or both.
    """
    m = row.get("metrics") or {}
    ret = m.get("accuracy_retention")
    ratio = m.get("compression_ratio")
    if ret is None or ratio is None:
        return None
    try:
        return float(ret) * float(ratio)
    except (TypeError, ValueError):
        return None


def format_table(results: list[dict[str, Any]]) -> str:
    headers = [
        "technique",
        "role",
        "perplexity",
        "quality_ret",
        "size_MB",
        "ratio",
        "density",
        "lat_p50_ms",
        "tok/s",
        "kl",
    ]
    rows: list[list[str]] = [headers]
    for row in results:
        m = row.get("metrics", {})
        extra = m.get("extra") or {}
        size_bytes = extra.get("model_size_bytes") or m.get("state_dict_bytes") or m.get("dense_fp32_bytes")
        params = row.get("technique_params") or {}
        rows.append(
            [
                str(row.get("technique", "")),
                str(params.get("role", "-")),
                _fmt(m.get("perplexity"), 2),
                _fmt(m.get("accuracy_retention"), 3),
                _mb(size_bytes),
                _fmt(m.get("compression_ratio"), 2),
                _fmt(_density(row), 3),
                _fmt(m.get("latency_ms_p50"), 1),
                _fmt(m.get("throughput_samples_s"), 1),
                _fmt(extra.get("kl_mean"), 4),
            ]
        )
    widths = [max(len(r[i]) for r in rows) for i in range(len(headers))]
    lines = []
    for i, row in enumerate(rows):
        line = "  ".join(cell.ljust(widths[j]) for j, cell in enumerate(row))
        lines.append(line)
        if i == 0:
            lines.append("  ".join("-" * w for w in widths))
    return "\n".join(lines)


def render_markdown(
    results: list[dict[str, Any]],
    experiment: str,
    transform_source: str = "",
    reference_model: str = "",
) -> str:
    table = format_table(results)
    front = pareto_front(results, x_key="metrics.state_dict_bytes")
    names = ", ".join(r.get("technique", "?") for r in front) or "(none)"
    baseline = _find_baseline(results)
    baseline_ppl = None
    baseline_name = None
    baseline_role = None
    if baseline:
        baseline_ppl = baseline.get("metrics", {}).get("perplexity")
        baseline_name = baseline.get("technique")
        baseline_role = (baseline.get("technique_params") or {}).get("role")
    references = [
        r.get("technique", "?")
        for r in results
        if (r.get("technique_params") or {}).get("role") == "reference"
    ]
    candidates = [
        r.get("technique", "?")
        for r in results
        if (r.get("technique_params") or {}).get("role") == "candidate"
    ]
    lines = [
        f"# {experiment}",
        "",
        "Objective: **intelligence density** — intelligence per unit substrate (PrismML-style).",
        "A transformation wins by raising density: shrink substrate, raise intelligence, or both.",
        "Served models are scored on llama-server; BF16 weights on disk are transform input only.",
        "Relative metrics are measured against the **reference** (Q4_K_M), not BF16.",
        "",
        "## Results",
        "",
        f"```\n{table}\n```",
        "",
        "**perplexity** — lower is better (the intelligence proxy).",
        "**quality_ret** — intelligence vs the reference (1.0 = matches Q4_K_M).",
        "**ratio** — size vs the reference (higher = smaller than Q4_K_M).",
        "**density** — `quality_ret × ratio`, intelligence per byte vs the reference; **> 1.0 beats the reference**.",
        "**kl** — mean KL drift on in-process transforms (lower = closer behavior).",
        "",
    ]
    if transform_source:
        lines.append(f"Transform source (on disk): `{transform_source}`")
        lines.append("")
    if baseline_name and baseline_ppl is not None:
        label = "Reference" if baseline_role == "reference" else "Baseline"
        lines.append(f"{label} ({baseline_name}) perplexity: **{float(baseline_ppl):.2f}**")
        lines.append("")
    if reference_model and reference_model != baseline_name:
        lines.append(f"Configured reference: `{reference_model}`")
        lines.append("")
    if references:
        lines.append(f"Reference quantizations: {', '.join(references)}")
        lines.append("")
    if candidates:
        lines.append(f"Experimental candidates: {', '.join(candidates)}")
        lines.append("")
    lines.extend(
        [
            "## Pareto front (the intelligence-density frontier: smaller and/or smarter)",
            "",
            names,
        ]
    )
    return "\n".join(lines)


def _fmt(value: Any, digits: int) -> str:
    if value is None:
        return "-"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _mb(value: Any) -> str:
    if value is None:
        return "-"
    try:
        return f"{float(value) / (1024 * 1024):.3f}"
    except (TypeError, ValueError):
        return "-"
