from __future__ import annotations

from isoquant.compare import (
    _find_original,
    _scoring_diagnostic_lines,
    _verdict,
    format_table,
    pareto_front,
    render_markdown,
)


def test_find_original_prefers_reference():
    rows = [
        {"technique": "Qwen3.8-27B-my-method", "technique_params": {"role": "candidate"}},
        {"technique": "Qwen 3.8 27B", "technique_params": {"role": "reference"}},
    ]
    assert _find_original(rows)["technique"] == "Qwen 3.8 27B"


def test_render_markdown_mentions_original():
    rows = [
        {
            "technique": "Qwen 3.8 27B",
            "technique_params": {"role": "reference"},
            "metrics": {
                "perplexity": 5.2,
                "quality_score": 0.19,
                "accuracy_retention": 1.0,
                "state_dict_bytes": 17_700_000_000,
                "compression_ratio": 1.0,
            },
        },
        {
            "technique": "Qwen3.8-27B-my-method",
            "technique_params": {"role": "candidate"},
            "metrics": {
                "perplexity": 5.0,
                "quality_score": 0.2,
                "accuracy_retention": 1.04,
                "state_dict_bytes": 15_000_000_000,
                "compression_ratio": 1.18,
            },
        },
    ]
    md = render_markdown(
        rows,
        "demo",
        transform_source=r"C:\models\BF16\Qwen3.8-27B-BF16-00001-of-00002.gguf",
        reference_model="Qwen 3.8 27B",
    )
    assert "bf16" in md.lower()
    assert "Qwen 3.8 27B" in md
    assert "Reference" in md


def _row(technique, role, accuracy, state_bytes, retention):
    return {
        "technique": technique,
        "technique_params": {"role": role},
        "metrics": {
            "accuracy": accuracy,
            "quality_score": accuracy,
            "state_dict_bytes": state_bytes,
            "accuracy_retention": retention,
        },
    }


def test_verdict_ref_pass_and_below_floor():
    ref = _row("ref-model", "reference", 0.9, 16_000_000_000, 1.0)
    good = _row("good", "candidate", 0.87, 6_000_000_000, 0.967)
    bad = _row("bad", "candidate", 0.4, 3_000_000_000, 0.444)
    na = _row("na", "candidate", None, 3_000_000_000, None)
    assert _verdict(ref, 0.95) == "ref"
    assert _verdict(good, 0.95) == "PASS"
    assert _verdict(bad, 0.95) == "BELOW FLOOR"
    assert _verdict(na, 0.95) == "n/a"


def test_pareto_front_excludes_below_floor():
    rows = [
        _row("ref-model", "reference", 0.9, 16_000_000_000, 1.0),
        _row("good", "candidate", 0.87, 6_000_000_000, 0.967),
        _row("bad", "candidate", 0.4, 3_000_000_000, 0.444),
    ]
    floored = [r["technique"] for r in pareto_front(rows, x_key="metrics.state_dict_bytes", floor=0.95)]
    assert "bad" not in floored  # ~5x smaller but only ~44% accuracy -> disqualified
    assert "good" in floored and "ref-model" in floored
    # without a floor, the tiny-but-dumb one is on the frontier (the old, misleading behavior)
    no_floor = [r["technique"] for r in pareto_front(rows, x_key="metrics.state_dict_bytes")]
    assert "bad" in no_floor


def test_render_markdown_disqualifies_below_floor():
    rows = [
        _row("ref-model", "reference", 0.9, 16_000_000_000, 1.0),
        _row("good", "candidate", 0.87, 6_000_000_000, 0.967),
        _row("bad", "candidate", 0.4, 3_000_000_000, 0.444),
    ]
    md = render_markdown(rows, "demo", floor=0.95)
    assert "BELOW FLOOR" in md and "PASS" in md
    assert "Disqualified" in md and "bad" in md
    front_section = md.split("## Pareto front")[1]
    assert "bad" not in front_section
    assert "good" in front_section


def test_format_table_has_cc_acc_column():
    row = _row("m", "candidate", 0.8, 6_000_000_000, 1.0)
    row["metrics"]["extra"] = {"accuracy_cc": 0.733}
    table = format_table([row])
    assert "cc_acc" in table
    assert "0.733" in table


def test_scoring_diagnostic_lines_flag_bias():
    biased = _row("biased", "candidate", 0.7, 5_000_000_000, 0.9)
    biased["metrics"]["extra"] = {
        "accuracy_cc": 0.6,
        "kappa": 0.5,
        "letter_pred": {"A": 0.1, "B": 0.45, "C": 0.3, "D": 0.15},
    }
    lines = _scoring_diagnostic_lines([biased])
    assert any("bias: B" in ln for ln in lines)

    ok = _row("ok", "candidate", 0.8, 5_000_000_000, 1.0)
    ok["metrics"]["extra"] = {
        "accuracy_cc": 0.73,
        "kappa": 0.72,
        "letter_pred": {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25},
    }
    lines2 = _scoring_diagnostic_lines([ok])
    assert not any("bias:" in ln for ln in lines2)

    # non-MCQ rows (no letter_pred) produce no diagnostics
    assert _scoring_diagnostic_lines([_row("plain", "candidate", 0.5, 1_000_000, 0.5)]) == []
