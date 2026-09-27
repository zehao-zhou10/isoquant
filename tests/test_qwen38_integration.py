from __future__ import annotations

import os
import urllib.error

import pytest

from isoquant.config import load_config
from isoquant.runner import run_experiment

pytestmark = pytest.mark.skipif(
    os.getenv("ISOQUANT_INTEGRATION") != "1",
    reason="set ISOQUANT_INTEGRATION=1 to hit your local llama-server",
)


def test_qwen38_llama_frontier():
    cfg = load_config("configs/qwen38_llama.yaml")
    try:
        results = run_experiment(cfg)
    except (urllib.error.URLError, ConnectionError, RuntimeError) as exc:
        pytest.skip(f"llama-server unavailable: {exc}")
    names = [r.technique for r in results]
    assert names[0] == cfg["task"]["reference_model"]
    assert "Qwen 3.8 27B" in names
