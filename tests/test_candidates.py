from __future__ import annotations

import isoquant.candidates as cand


def test_build_candidate_args_core():
    args = cand.build_candidate_args(
        "bin/llama-server.exe", "models/x.gguf", 8081, alias="x", ctx_size=2048, gpu_layers=0
    )
    assert args[0] == "bin/llama-server.exe"
    assert "--model" in args and args[args.index("--model") + 1] == "models/x.gguf"
    assert "--port" in args and args[args.index("--port") + 1] == "8081"
    assert "--alias" in args and args[args.index("--alias") + 1] == "x"
    assert args[args.index("--n-gpu-layers") + 1] == "0"
    assert args[args.index("--ctx-size") + 1] == "2048"
    assert "--cache-type-k" in args and "--cache-type-v" in args


def test_build_candidate_args_extra_and_cache_optional():
    args = cand.build_candidate_args(
        "b", "m.gguf", 8082, alias="m", cache_type="", extra_args=["--flash-attn", "on"]
    )
    assert "--cache-type-k" not in args
    assert args[-2:] == ["--flash-attn", "on"]


def test_wait_ready_matches_alias():
    calls = {"n": 0}

    def lister(base_url):  # noqa: ARG001
        calls["n"] += 1
        if calls["n"] < 2:
            return []
        return [{"id": "other"}]

    assert cand.wait_ready("http://x", alias="other", timeout=5, poll_interval=0.001, lister=lister) is True
    assert calls["n"] >= 2


def test_wait_ready_alias_not_found_times_out():
    def lister(base_url):  # noqa: ARG001
        return [{"id": "other"}]

    assert (
        cand.wait_ready("http://x", alias="want", timeout=0.01, poll_interval=0.001, lister=lister)
        is False
    )


def test_wait_ready_any_model_when_no_alias():
    assert cand.wait_ready("http://x", timeout=1, poll_interval=0.001, lister=lambda u: [{"id": "m"}]) is True
    assert cand.wait_ready("http://x", timeout=0.01, poll_interval=0.001, lister=lambda u: []) is False


def test_candidate_entries_parses_dicts_and_strings():
    cfg = {"candidates": [{"gguf": "a/b.gguf"}, {"gguf": "c/d.gguf", "label": "D"}, "e/f.gguf", {"label": "no-gguf"}]}
    entries = cand._candidate_entries(cfg)
    assert [e["label"] for e in entries] == ["b", "D", "f"]
    assert [e["gguf"] for e in entries] == ["a/b.gguf", "c/d.gguf", "e/f.gguf"]


def test_base_url_of():
    assert cand.base_url_of(8081) == "http://127.0.0.1:8081"
