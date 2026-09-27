from __future__ import annotations

import json
import subprocess
import time
import urllib.error
from pathlib import Path
from typing import Any, Callable

from isoquant.backend.llama_client import list_models
from isoquant.compare import format_table, pareto_front, render_markdown
from isoquant.hardware import capture_hardware, capture_versions
from isoquant.runner import _fill_relative_metrics, _slug
from isoquant.tasks.llama_server import LlamaServer
from isoquant.types import MetricBundle, RunResult


def base_url_of(port: int) -> str:
    return f"http://127.0.0.1:{port}"


def build_candidate_args(
    binary: str,
    model_path: str,
    port: int,
    alias: str | None = None,
    ctx_size: int = 4096,
    gpu_layers: int = 0,
    cache_type: str = "q4_0",
    extra_args: list[str] | None = None,
) -> list[str]:
    """Args for a standalone benchmark llama-server.

    CPU-first by default (``gpu_layers=0``): the reference already owns the GPU, so
    candidates are served on CPU to avoid evicting it. ``extra_args`` can override.
    """
    args = [str(binary), "--model", str(model_path), "--host", "127.0.0.1", "--port", str(port)]
    if alias:
        args += ["--alias", str(alias)]
    args += ["--ctx-size", str(int(ctx_size)), "--n-gpu-layers", str(int(gpu_layers))]
    if cache_type:
        args += ["--cache-type-k", str(cache_type), "--cache-type-v", str(cache_type)]
    args += ["--jinja"]
    if extra_args:
        args += [str(a) for a in extra_args]
    return args


def wait_ready(
    base_url: str,
    alias: str | None = None,
    timeout: float = 300.0,
    poll_interval: float = 1.0,
    lister: Callable[[str], list[dict[str, Any]]] | None = None,
) -> bool:
    """Poll ``/v1/models`` until a model is served (optionally one matching ``alias``)."""
    lister = lister or list_models
    deadline = time.monotonic() + max(timeout, 0.0)
    while True:
        try:
            models = lister(base_url)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            models = None
        matched = False
        if models:
            if alias:
                matched = any(
                    row.get("id") == alias or alias in (row.get("aliases") or []) for row in models
                )
            else:
                matched = True
        if matched:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(min(poll_interval, max(deadline - time.monotonic(), 0.0)) or poll_interval)


def stop_server(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass


def _make_task(base_url: str, task_cfg: dict[str, Any]) -> LlamaServer:
    return LlamaServer(
        base_url=base_url,
        max_tokens=int(task_cfg.get("max_tokens", 64)),
        warmup=int(task_cfg.get("warmup", 1)),
        runs=int(task_cfg.get("runs", 2)),
        mcqa=bool(task_cfg.get("mcqa", True)),
        mcqa_n=task_cfg.get("mcqa_n"),
        mcqa_max_tokens=int(task_cfg.get("mcqa_max_tokens", 16)),
        mcqa_temperature=float(task_cfg.get("mcqa_temperature", 0.0)),
    )


def _metric_bundle(
    task: LlamaServer, model_id: str, size_bytes_fallback: int | None = None
) -> MetricBundle:
    quality = task.evaluate_model_id(model_id)
    size_bytes = int(quality.get("model_size_bytes") or 0)
    if not size_bytes and size_bytes_fallback:
        size_bytes = int(size_bytes_fallback)
    n_params = int(quality.get("n_params") or 0)
    dense_fp32 = n_params * 4 if n_params else size_bytes
    extra = {
        k: v
        for k, v in quality.items()
        if k not in {"perplexity", "quality_score", "model_size_bytes", "n_params"}
    }
    extra["model_size_bytes"] = size_bytes
    return MetricBundle(
        perplexity=quality.get("perplexity"),
        quality_score=quality.get("quality_score"),
        accuracy=quality.get("accuracy"),
        num_params=n_params,
        num_nonzero=n_params,
        state_dict_bytes=size_bytes,
        dense_fp32_bytes=dense_fp32,
        latency_ms_p50=quality.get("latency_ms_p50"),
        throughput_samples_s=quality.get("throughput_samples_s"),
        extra=extra,
    )


def _candidate_entries(cfg: dict[str, Any]) -> list[dict[str, str]]:
    entries: list[dict[str, str]] = []
    for item in cfg.get("candidates") or []:
        if isinstance(item, dict):
            gguf = str(item.get("gguf") or item.get("model") or "")
            if not gguf:
                continue
            entries.append({"gguf": gguf, "label": str(item.get("label") or Path(gguf).stem)})
        else:
            gguf = str(item)
            entries.append({"gguf": gguf, "label": Path(gguf).stem})
    return entries


def _result(
    cfg: dict[str, Any],
    technique: str,
    role: str,
    params: dict[str, Any],
    metrics: MetricBundle,
    seed: int,
    hardware: dict[str, Any],
    versions: dict[str, Any],
    duration: float,
    notes: str,
) -> RunResult:
    return RunResult(
        experiment=str(cfg.get("name", "compare-candidates")),
        task="llama_server",
        technique=technique,
        technique_params={**params, "role": role},
        metrics=metrics.as_dict(),
        hardware=hardware,
        versions=versions,
        seed=seed,
        duration_s=duration,
        notes=notes,
    )


def _write_outputs(
    cfg: dict[str, Any], output_dir: Path, results: list[RunResult], reference_model: str
) -> None:
    payload = [r.as_dict() for r in results]
    (output_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for r in results:
        (output_dir / f"{_slug(r.technique)}.json").write_text(
            json.dumps(r.as_dict(), indent=2), encoding="utf-8"
        )
    transform_source = str((cfg.get("task") or {}).get("transform_source", ""))
    floor = float(cfg.get("accuracy_floor", 0.95) or 0.95)
    md = render_markdown(
        payload,
        str(cfg.get("name", "compare-candidates")),
        transform_source=transform_source,
        reference_model=reference_model,
        floor=floor,
    )
    (output_dir / "summary.md").write_text(md, encoding="utf-8")
    print("\n" + format_table(payload, floor=floor))
    front = pareto_front(payload, x_key="metrics.state_dict_bytes", floor=floor)
    print("Pareto front: " + (", ".join(r.get("technique", "?") for r in front) or "(none)"))
    print(f"\nWrote {output_dir / 'summary.md'}")


def run_candidate_comparison(cfg: dict[str, Any]) -> list[RunResult]:
    """Score candidate GGUFs against a locked reference, one benchmark server at a time.

    The reference is read once from its own (agent-serving) server and never evicted.
    Each candidate is served on a dedicated port with a CPU-first profile, measured,
    and torn down before the next.
    """
    ref_cfg = dict(cfg.get("reference") or {})
    benchmark = dict(cfg.get("benchmark") or {})
    task_cfg = dict(cfg.get("task") or {})
    seed = int(cfg.get("seed", 42))
    output_dir = Path(cfg.get("output_dir", "results")) / str(cfg.get("name", "compare-candidates"))
    output_dir.mkdir(parents=True, exist_ok=True)

    ref_url = str(ref_cfg.get("base_url", "http://127.0.0.1:8080")).rstrip("/")
    ref_model = str(ref_cfg.get("model", "Qwen 3.8 27B"))
    ref_task = _make_task(ref_url, task_cfg)

    binary = str(benchmark.get("binary") or "")
    if not binary:
        raise ValueError("benchmark.binary (path to llama-server) is required")
    benchmark_port = int(benchmark.get("port", 8081))
    benchmark_url = base_url_of(benchmark_port)
    ctx_size = int(benchmark.get("ctx_size", 4096))
    gpu_layers = int(benchmark.get("gpu_layers", 0))
    cache_type = str(benchmark.get("cache_type", "q4_0"))
    extra_args = list(benchmark.get("extra_args") or [])
    ready_timeout = float(benchmark.get("ready_timeout", 300))
    log_dir = output_dir / "server-logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    hardware = capture_hardware()
    versions = capture_versions()
    results: list[RunResult] = []
    baseline_metrics: MetricBundle | None = None

    print(f"Measuring reference '{ref_model}' at {ref_url} ...")
    started = time.perf_counter()
    ref_notes = ""
    try:
        ref_metrics = _metric_bundle(ref_task, ref_model)
    except Exception as exc:  # noqa: BLE001
        ref_notes = f"{type(exc).__name__}: {exc}"
        ref_metrics = MetricBundle()
        print(f"[reference] FAILED: {ref_notes}")
    ref_duration = time.perf_counter() - started
    _fill_relative_metrics(ref_metrics, None, is_baseline=not ref_notes)
    results.append(
        _result(
            cfg, ref_model, "reference", {"model": ref_model, "url": ref_url},
            ref_metrics, seed, hardware, versions, ref_duration, ref_notes,
        )
    )
    if not ref_notes:
        baseline_metrics = ref_metrics

    for entry in _candidate_entries(cfg):
        gguf = entry["gguf"]
        label = _slug(entry["label"])
        print(f"\nServing candidate '{label}' ({gguf}) on port {benchmark_port} ...")
        args = build_candidate_args(
            binary, gguf, benchmark_port, alias=entry["label"],
            ctx_size=ctx_size, gpu_layers=gpu_layers, cache_type=cache_type, extra_args=extra_args,
        )
        log_path = log_dir / f"{label}.log"
        log_file = open(log_path, "w", encoding="utf-8")
        proc: subprocess.Popen | None = None
        started = time.perf_counter()
        cand_notes = ""
        metrics = MetricBundle()
        try:
            gguf_path = Path(gguf)
            if not gguf_path.is_file():
                raise FileNotFoundError(f"candidate GGUF not found: {gguf}")
            size_fallback = gguf_path.stat().st_size
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.Popen(args, stdout=log_file, stderr=subprocess.STDOUT, creationflags=creationflags)
            if not wait_ready(benchmark_url, alias=entry["label"], timeout=ready_timeout):
                raise TimeoutError(f"benchmark server for '{label}' did not become ready (see {log_path})")
            cand_task = _make_task(benchmark_url, task_cfg)
            metrics = _metric_bundle(cand_task, entry["label"], size_bytes_fallback=size_fallback)
        except Exception as exc:  # noqa: BLE001
            cand_notes = f"{type(exc).__name__}: {exc}"
            print(f"[candidate {label}] FAILED: {cand_notes}")
        finally:
            stop_server(proc)
            log_file.close()
        duration = time.perf_counter() - started
        _fill_relative_metrics(metrics, baseline_metrics)
        results.append(
            _result(
                cfg, label, "candidate",
                {"gguf": gguf, "label": entry["label"], "url": benchmark_url},
                metrics, seed, hardware, versions, duration, cand_notes,
            )
        )

    _write_outputs(cfg, output_dir, results, reference_model=ref_model)
    return results
