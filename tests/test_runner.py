from __future__ import annotations

from unittest.mock import patch

import pytest

from isoquant.compare import format_table, pareto_front
from isoquant.runner import run_llama_experiment
from isoquant.tasks.llama_server import LlamaServer


def test_llama_runner_scores_reference_not_bf16(tmp_path):
    task = LlamaServer(base_url="http://127.0.0.1:8080", runs=1, warmup=0)
    cfg = {
        "name": "ci-qwen38",
        "seed": 0,
        "output_dir": str(tmp_path),
        "task": {
            "name": "llama_server",
            "base_url": "http://127.0.0.1:8080",
            "transform_source": r"C:\models\BF16\Qwen3.8-27B-BF16-00001-of-00002.gguf",
            "reference_model": "Qwen 3.8 27B",
        },
        "techniques": [
            {"name": "llama_model", "model": "Qwen 3.8 27B", "role": "reference"},
            {"name": "llama_model", "model": "Qwen3.8-27B-my-method", "role": "candidate"},
        ],
    }

    def fake_eval(model_id: str) -> dict[str, float]:
        sizes = {
            "Qwen 3.8 27B": 17_700_000_000,
            "Qwen3.8-27B-my-method": 15_000_000_000,
        }
        ppl = 5.2 if model_id == "Qwen 3.8 27B" else 5.1
        return {
            "perplexity": ppl,
            "quality_score": 1.0 / ppl,
            "mean_logprob": -1.6,
            "latency_ms_p50": 120.0,
            "throughput_samples_s": 8.0,
            "model_size_bytes": sizes[model_id],
            "n_params": 27_000_000_000,
        }

    with patch.object(task, "evaluate_model_id", side_effect=fake_eval):
        results = run_llama_experiment(cfg, task)

    assert [r.technique for r in results] == ["Qwen 3.8 27B", "Qwen3.8-27B-my-method"]
    reference = results[0]
    candidate = results[1]
    assert reference.metrics["compression_ratio"] == 1.0
    assert reference.metrics["accuracy_retention"] == 1.0
    assert candidate.metrics["compression_ratio"] > 1.0
    assert candidate.metrics["accuracy_retention"] > 1.0
    assert (tmp_path / "ci-qwen38" / "summary.json").exists()


def test_fill_relative_no_baseline_does_not_vacuously_pass():
    from isoquant.runner import _fill_relative_metrics
    from isoquant.types import MetricBundle

    # No baseline measured (reference failed): retention stays None (verdict "n/a"),
    # NOT 1.0, which would let a candidate clear the floor for no reason.
    cand = MetricBundle(accuracy=0.9, quality_score=0.9)
    _fill_relative_metrics(cand, None)
    assert cand.accuracy_retention is None
    assert cand.compression_ratio == 1.0

    # The reference row itself is 1.0 by definition.
    ref = MetricBundle(accuracy=0.8, quality_score=0.8)
    _fill_relative_metrics(ref, None, is_baseline=True)
    assert ref.accuracy_retention == 1.0

    # A valid baseline still computes retention (chance-corrected when present).
    base = MetricBundle(accuracy=0.8, quality_score=0.8, extra={"accuracy_cc": 0.667})
    cand2 = MetricBundle(accuracy=0.76, quality_score=0.76, extra={"accuracy_cc": 0.64})
    _fill_relative_metrics(cand2, base)
    assert cand2.accuracy_retention == pytest.approx(0.64 / 0.667)


def test_pareto_and_table():
    rows = [
        {
            "technique": "Qwen 3.8 27B",
            "technique_params": {"role": "reference"},
            "metrics": {
                "perplexity": 10.0,
                "quality_score": 0.1,
                "dense_fp32_bytes": 100,
                "state_dict_bytes": 100,
                "num_params": 10,
                "sparsity": 0.0,
            },
        },
        {
            "technique": "Qwen3.8-27B-my-method",
            "technique_params": {"role": "candidate"},
            "metrics": {
                "perplexity": 12.0,
                "quality_score": 0.083,
                "dense_fp32_bytes": 50,
                "state_dict_bytes": 50,
                "num_params": 5,
                "sparsity": 0.0,
            },
        },
    ]
    front = pareto_front(rows, x_key="metrics.state_dict_bytes")
    names = [r["technique"] for r in front]
    assert "Qwen3.8-27B-my-method" in names
    assert "Qwen 3.8 27B" in names
    table = format_table(rows)
    assert "Qwen 3.8 27B" in table
    assert "perplexity" in table
    assert "role" in table


def test_llama_reference_model_resolution():
    from isoquant.runner import _resolve_original_model, _resolve_reference_model, _technique_role

    techniques = [{"name": "llama_model", "model": "Qwen 3.8 27B", "role": "reference"}]
    task_cfg = {"reference_model": "Qwen 3.8 27B"}
    assert _resolve_reference_model(task_cfg, techniques) == "Qwen 3.8 27B"
    assert _resolve_original_model({"baseline_model": "legacy"}) == "legacy"
    assert (
        _technique_role(
            {"name": "llama_model", "model": "Qwen 3.8 27B", "role": "reference"},
            "Qwen 3.8 27B",
            "Qwen 3.8 27B",
        )
        == "reference"
    )
    assert _technique_role({"name": "llama_model", "model": "cand"}, "cand", "ref") == "candidate"
