from __future__ import annotations

import math

from isoquant.config import load_config
from isoquant.runner import run_experiment


def test_tiny_hybrid_transform_eval_loop(tmp_path):
    cfg = load_config("configs/tiny_hybrid.yaml")
    cfg["output_dir"] = str(tmp_path)

    results = run_experiment(cfg)
    names = {r.technique for r in results}
    assert {"identity", "hybrid_q4", "quantize_gptq", "svdquant", "quantize_vq"} <= names

    by_name = {r.technique: r for r in results}

    # No technique should have been skipped on this CPU-feasible stand-in.
    for r in results:
        assert r.notes == "", f"{r.technique} was skipped: {r.notes}"

    # The identity baseline is a finite, >1 perplexity and retention 1.0 by definition.
    base = by_name["identity"]
    assert base.metrics["perplexity"] is not None and base.metrics["perplexity"] > 1.0
    assert base.metrics["accuracy_retention"] == 1.0

    # Every quantized candidate reports a finite perplexity, real bytes, and a size reduction.
    for name in ("hybrid_q4", "quantize_gptq", "svdquant", "quantize_vq"):
        m = by_name[name].metrics
        assert m["perplexity"] is not None and math.isfinite(m["perplexity"]) and m["perplexity"] > 1.0
        assert m["state_dict_bytes"] > 0
        assert m["quantized_weight_bytes"] is not None
        assert m["compression_ratio"] is not None and m["compression_ratio"] >= 1.0

    # At least one candidate is genuinely smaller than the fp32 baseline.
    assert any(by_name[n].metrics["compression_ratio"] > 1.0 for n in ("hybrid_q4", "quantize_gptq", "svdquant"))
