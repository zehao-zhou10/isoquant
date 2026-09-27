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
    floor: float | None = None,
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
        if floor is not None:
            ret = _lookup(row, "metrics.accuracy_retention")
            if ret is not None and ret < floor:
                continue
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


def _verdict(row: dict[str, Any], floor: float) -> str:
    """A candidate must clear the accuracy floor; size only counts among survivors."""
    if (row.get("technique_params") or {}).get("role") == "reference":
        return "ref"
    ret = (row.get("metrics") or {}).get("accuracy_retention")
    if ret is None:
        return "n/a"
    try:
        return "PASS" if float(ret) >= floor else "BELOW FLOOR"
    except (TypeError, ValueError):
        return "n/a"


def format_table(results: list[dict[str, Any]], floor: float = 0.95) -> str:
    headers = [
        "technique",
        "role",
        "accuracy",
        "cc_acc",
        "perplexity",
        "quality_ret",
        "verdict",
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
                _fmt(m.get("accuracy"), 3),
                _fmt(extra.get("accuracy_cc"), 3),
                _fmt(m.get("perplexity"), 2),
                _fmt(m.get("accuracy_retention"), 3),
                _verdict(row, floor),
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


def _scoring_diagnostic_lines(results: list[dict[str, Any]]) -> list[str]:
    """Per-model chance-correction + letter-bias diagnostics (only for MCQ-scored models)."""

    def _f(value: Any) -> str:
        return f"{float(value):.3f}" if value is not None else "-"

    lines = [
        "## Scoring diagnostics (chance-correction & letter bias)",
        "",
        "`cc = (acc − 1/4)/(1 − 1/4)` (uniform guesser → 0, perfect → 1); `κ` = Cohen's kappa (bias-aware).",
        "A predicted-letter share above 0.35 is flagged as letter/position bias.",
        "",
    ]
    rendered: list[str] = []
    for row in results:
        m = row.get("metrics") or {}
        extra = m.get("extra") or {}
        pred = extra.get("letter_pred") or {}
        if not pred:
            continue
        acc = m.get("accuracy")
        cc = extra.get("accuracy_cc")
        kappa = extra.get("kappa")
        pred_str = " ".join(f"{L} {pred.get(L, 0):.3f}" for L in "ABCD")
        max_letter = max("ABCD", key=lambda L: pred.get(L, 0))
        max_share = pred.get(max_letter, 0)
        role = (row.get("technique_params") or {}).get("role", "-")
        flag = f" · **bias: {max_letter} {max_share:.3f}**" if max_share > 0.35 else ""
        rendered.append(
            f"- **{row.get('technique', '?')}** ({role}): acc {_f(acc)} · cc {_f(cc)} · κ {_f(kappa)} · pred {pred_str}{flag}"
        )
    if not rendered:
        return []
    lines.extend(rendered)
    lines.append("")
    return lines


def render_markdown(
    results: list[dict[str, Any]],
    experiment: str,
    transform_source: str = "",
    reference_model: str = "",
    floor: float = 0.95,
) -> str:
    table = format_table(results, floor=floor)
    front = pareto_front(results, x_key="metrics.state_dict_bytes", floor=floor)
    names = ", ".join(r.get("technique", "?") for r in front) or "(none)"
    baseline = _find_baseline(results)
    baseline_ppl = None
    baseline_acc = None
    baseline_name = None
    baseline_role = None
    if baseline:
        bm = baseline.get("metrics", {})
        baseline_ppl = bm.get("perplexity")
        baseline_acc = bm.get("accuracy")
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
    disqualified = [r.get("technique", "?") for r in results if _verdict(r, floor) == "BELOW FLOOR"]
    lines = [
        f"# {experiment}",
        "",
        "Objective: **raise intelligence per unit substrate — but never by trading away real intelligence.**",
        "Two axes are reported: **accuracy** (quality) and **size**. A candidate must first clear the",
        "**accuracy floor** to be a valid comparison; size is only rewarded among candidates that clear it.",
        "",
        f"**Decision rule:** a candidate passes if `quality_ret >= {floor:.2f}` (retains at least {floor:.0%} of the",
        "reference's **chance-corrected** accuracy). Below the floor it is disqualified regardless of size.",
        "Among passing candidates, the **Pareto front** (size vs accuracy) is the primary artifact.",
        "Served models are scored on a standard multiple-choice benchmark (MMLU sample); BF16 weights on disk",
        "are transform input only. Relative metrics are measured against the **reference** (Q4_K_M), not BF16.",
        "",
        "## Results",
        "",
        f"```\n{table}\n```",
        "",
        "**accuracy** — raw multiple-choice accuracy (0–1).",
        "**cc_acc** — chance-corrected accuracy: `(acc − 0.25)/0.75` (uniform guesser → 0, perfect → 1).",
        "**quality_ret** — chance-corrected accuracy vs the reference (1.0 = matches); this drives the floor.",
        "**verdict** — `PASS` clears the accuracy floor; `BELOW FLOOR` is disqualified regardless of size.",
        "**size_MB** — model size; **ratio** — reference/candidate size (higher = smaller).",
        "**density** — secondary lens: ratio of quality-per-byte vs the reference (not a pass/fail verdict).",
        "**perplexity** / **kl** — in-process proxies (lower is better), when available.",
        "",
    ]
    if disqualified:
        lines.append(f"**Disqualified (below the {floor:.2f} accuracy floor):** {', '.join(disqualified)}")
        lines.append("")
    if transform_source:
        lines.append(f"Transform source (on disk): `{transform_source}`")
        lines.append("")
    if baseline_name and (baseline_ppl is not None or baseline_acc is not None):
        label = "Reference" if baseline_role == "reference" else "Baseline"
        parts: list[str] = []
        if baseline_acc is not None:
            parts.append(f"accuracy: **{float(baseline_acc):.3f}**")
        if baseline_ppl is not None:
            parts.append(f"perplexity: **{float(baseline_ppl):.2f}**")
        lines.append(f"{label} ({baseline_name}) " + ", ".join(parts))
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
    lines.extend(_scoring_diagnostic_lines(results))
    lines.extend(
        [
            "## Pareto front (among floor-passing candidates: smallest and/or smartest)",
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
