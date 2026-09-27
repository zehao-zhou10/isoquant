from __future__ import annotations

import time
import urllib.error
from typing import Any

import torch.nn as nn

from isoquant.backend.llama_client import chat_completion, find_model
from isoquant.mcqa import evaluate_mcqa, load_benchmark
from isoquant.registry import register
from isoquant.tasks.base import Task

_DEFAULT_PROMPTS = [
    "Explain why the sky is blue in two sentences.",
    "Write a Python function that checks if a number is prime.",
    "List three differences between RAM and VRAM.",
]


@register("task")
class LlamaServer(Task):
    """Evaluate models served by a llama.cpp server (OpenAI-compatible API).

    Each technique should be a `llama_model` pointing at a model id/alias
    registered on the server. The task's `original_model` is the FP16/BF16
    unquantized reference used as the quality baseline.
    """

    name = "llama_server"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        eval_prompts: list[str] | None = None,
        max_tokens: int = 64,
        logprob_chars: int = 512,
        warmup: int = 1,
        runs: int = 3,
        mcqa: bool = True,
        mcqa_n: int | None = None,
        mcqa_max_tokens: int = 32,
        mcqa_temperature: float = 0.0,
    ) -> None:
        super().__init__(
            base_url=base_url,
            eval_prompts=eval_prompts,
            max_tokens=max_tokens,
            logprob_chars=logprob_chars,
            warmup=warmup,
            runs=runs,
        )
        self.base_url = base_url.rstrip("/")
        self.eval_prompts = eval_prompts or list(_DEFAULT_PROMPTS)
        self.max_tokens = max_tokens
        self.logprob_chars = logprob_chars
        self.warmup = warmup
        self.runs = runs
        self.mcqa = mcqa
        self.mcqa_n = mcqa_n
        self.mcqa_max_tokens = mcqa_max_tokens
        self.mcqa_temperature = mcqa_temperature

    def build_model(self) -> nn.Module:
        raise NotImplementedError("llama_server does not load local PyTorch models")

    def train(self, model: nn.Module, device: str) -> nn.Module:
        raise NotImplementedError("llama_server does not train models")

    def example_inputs(self, batch_size: int = 1) -> dict[str, str]:
        return {"prompt": self.eval_prompts[0]}

    def model_meta(self, model_id: str) -> dict[str, Any]:
        row = find_model(self.base_url, model_id)
        if row is None:
            return {}
        return dict(row.get("meta") or {})

    def evaluate(self, model: nn.Module, device: str) -> dict[str, float]:
        raise NotImplementedError("use evaluate_model_id() for llama_server")

    def evaluate_model_id(self, model_id: str) -> dict[str, Any]:
        quality: dict[str, Any] = {}
        if self.mcqa:
            questions = load_benchmark()
            if self.mcqa_n:
                questions = questions[: self.mcqa_n]
            try:
                quality = evaluate_mcqa(
                    self.base_url,
                    model_id,
                    questions=questions,
                    max_tokens=self.mcqa_max_tokens,
                    temperature=self.mcqa_temperature,
                )
            except (urllib.error.URLError, TimeoutError) as exc:
                quality = {
                    "accuracy": None,
                    "n": 0,
                    "correct": 0,
                    "per_domain": {},
                    "error": f"{type(exc).__name__}: {exc}",
                }

        decode_tps: list[float] = []
        latencies: list[float] = []
        total_runs = self.warmup + self.runs
        for i in range(total_runs):
            prompt = self.eval_prompts[i % len(self.eval_prompts)]
            started = time.perf_counter()
            try:
                resp = chat_completion(
                    self.base_url,
                    model_id,
                    prompt,
                    max_tokens=self.max_tokens,
                    chat_template_kwargs={"enable_thinking": False},
                )
            except (urllib.error.URLError, TimeoutError) as exc:
                raise RuntimeError(f"chat failed for {model_id}: {exc}") from exc
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            if i < self.warmup:
                continue
            latencies.append(elapsed_ms)
            timings = resp.get("timings") or {}
            if "predicted_per_second" in timings:
                decode_tps.append(float(timings["predicted_per_second"]))
            usage = resp.get("usage") or {}
            completion_tokens = int(usage.get("completion_tokens") or 0)
            if completion_tokens > 0 and elapsed_ms > 0:
                decode_tps.append(completion_tokens / (elapsed_ms / 1000.0))

        accuracy = quality.get("accuracy")
        meta = self.model_meta(model_id)
        size_bytes = int(meta.get("size") or 0)
        return {
            "perplexity": None,
            "quality_score": accuracy,
            "accuracy": accuracy,
            "accuracy_cc": quality.get("accuracy_cc"),
            "kappa": quality.get("kappa"),
            "letter_gold": quality.get("letter_gold") or {},
            "letter_pred": quality.get("letter_pred") or {},
            "mcqa_n": quality.get("n"),
            "mcqa_correct": quality.get("correct"),
            "mcqa_per_domain": quality.get("per_domain") or {},
            "mcqa_samples": quality.get("samples") or [],
            "latency_ms_p50": _percentile(latencies, 50),
            "throughput_samples_s": (sum(decode_tps) / len(decode_tps)) if decode_tps else None,
            "model_size_bytes": size_bytes,
            "n_params": int(meta.get("n_params") or 0),
        }


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = int(round((pct / 100.0) * (len(ordered) - 1)))
    return float(ordered[idx])
