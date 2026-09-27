from __future__ import annotations

import copy
import inspect
import json
import re
import time
from pathlib import Path
from typing import Any

import torch

from isoquant.compare import format_table, render_markdown
from isoquant.hardware import capture_hardware, capture_versions
from isoquant.metrics.kl import measure_kl
from isoquant.metrics.latency import measure_latency, measure_peak_memory_mb
from isoquant.metrics.size import measure_size
from isoquant.registry import get_task, instantiate_technique
from isoquant.seed import set_seed
from isoquant.tasks.llama_server import LlamaServer
from isoquant.techniques.llama_model import LlamaModel
from isoquant.types import EvalContext, MetricBundle, RunResult

_CPU_TECHNIQUES = {"quantize_dynamic", "torchao_int8"}


def _cpu_bound(technique: Any) -> bool:
    """True if the technique (or any pipeline step) needs a CPU-only quantizer."""
    if technique.name in _CPU_TECHNIQUES:
        return True
    steps = getattr(technique, "steps", None)
    if not steps:
        return False
    return any(getattr(step, "name", "") in _CPU_TECHNIQUES for step in steps)


def _task_from_config(cfg: dict[str, Any]) -> Any:
    spec = dict(cfg["task"])
    name = spec.pop("name")
    cls = get_task(name)
    params = inspect.signature(cls.__init__).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        kwargs = spec
    else:
        kwargs = {key: value for key, value in spec.items() if key in params}
    return cls(**kwargs)


def _resolve_device(requested: str) -> str:
    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda"
        return "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return requested


def _slug(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", value).strip("_") or "model"


def _weight_bytes(metrics: MetricBundle) -> int | None:
    extra = metrics.extra or {}
    if extra.get("model_size_bytes"):
        return int(extra["model_size_bytes"])
    if extra.get("actual_weight_bytes"):
        return int(extra["actual_weight_bytes"])
    if metrics.quantized_weight_bytes:
        return metrics.quantized_weight_bytes
    if metrics.state_dict_bytes:
        return metrics.state_dict_bytes
    if metrics.dense_fp32_bytes:
        return metrics.dense_fp32_bytes
    return None


def _fill_relative_metrics(
    metrics: MetricBundle, baseline: MetricBundle | None, is_baseline: bool = False
) -> None:
    if is_baseline:
        # This row IS the reference: retention is 1.0 by definition.
        metrics.compression_ratio = 1.0
        metrics.accuracy_retention = 1.0
        return
    if baseline is None:
        # No baseline was measured — leave retention unset (verdict "n/a").
        # Defaulting to 1.0 here would let a candidate vacuously clear the floor.
        metrics.compression_ratio = 1.0
        metrics.accuracy_retention = None
        return
    baseline_bytes = _weight_bytes(baseline)
    candidate_bytes = _weight_bytes(metrics)
    if baseline_bytes:
        metrics.compression_ratio = baseline_bytes / max(candidate_bytes or baseline_bytes, 1)
    # Prefer chance-corrected accuracy for the retention floor (bias-aware); fall back to raw.
    b_cc = (baseline.extra or {}).get("accuracy_cc")
    m_cc = (metrics.extra or {}).get("accuracy_cc")
    if b_cc not in (None, 0) and m_cc is not None:
        metrics.accuracy_retention = m_cc / b_cc
    elif baseline.quality_score and metrics.quality_score:
        metrics.accuracy_retention = metrics.quality_score / baseline.quality_score
    elif baseline.accuracy not in (None, 0) and metrics.accuracy is not None:
        metrics.accuracy_retention = metrics.accuracy / baseline.accuracy


def evaluate_model(
    model: Any,
    task: Any,
    device: str,
    example_inputs: Any,
    latency_cfg: dict[str, Any],
) -> MetricBundle:
    quality = task.evaluate(model, device)
    size = measure_size(model)
    lat = measure_latency(
        model,
        example_inputs,
        device=device,
        warmup=int(latency_cfg.get("warmup", 3)),
        iterations=int(latency_cfg.get("iterations", 10)),
    )
    peak = measure_peak_memory_mb(model, example_inputs, device)
    extra = {k: v for k, v in quality.items() if k not in {"perplexity", "quality_score", "accuracy"}}
    extra["actual_weight_bytes"] = size["actual_weight_bytes"]
    return MetricBundle(
        perplexity=quality.get("perplexity"),
        quality_score=quality.get("quality_score"),
        accuracy=quality.get("accuracy"),
        num_params=size["num_params"],
        num_nonzero=size["num_nonzero"],
        sparsity=size["sparsity"],
        state_dict_bytes=size["state_dict_bytes"],
        dense_fp32_bytes=size["dense_fp32_bytes"],
        sparse_csr_estimate_bytes=size["sparse_csr_estimate_bytes"],
        quantized_weight_bytes=size["quantized_weight_bytes"],
        latency_ms_p50=lat["latency_ms_p50"],
        latency_ms_p95=lat["latency_ms_p95"],
        throughput_samples_s=lat["throughput_samples_s"],
        peak_memory_mb=peak,
        extra=extra,
    )


def _llama_metrics(task: LlamaServer, model_id: str) -> MetricBundle:
    quality = task.evaluate_model_id(model_id)
    size_bytes = int(quality.get("model_size_bytes") or 0)
    n_params = int(quality.get("n_params") or 0)
    dense_fp32 = n_params * 4 if n_params else size_bytes
    extra = {k: v for k, v in quality.items() if k not in {"perplexity", "quality_score", "model_size_bytes", "n_params"}}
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


def _resolve_original_model(task_cfg: dict[str, Any]) -> str:
    return str(task_cfg.get("original_model") or task_cfg.get("baseline_model", ""))


def _resolve_reference_model(task_cfg: dict[str, Any], techniques: list[Any]) -> str:
    if task_cfg.get("reference_model"):
        return str(task_cfg["reference_model"])
    for spec in techniques:
        if isinstance(spec, dict) and spec.get("role") == "reference" and spec.get("model"):
            return str(spec["model"])
    return _resolve_original_model(task_cfg)


def _resolve_llama_model_id(spec: dict[str, Any] | str, task_cfg: dict[str, Any]) -> str:
    if isinstance(spec, str):
        return spec
    if spec.get("name") == "llama_model":
        return str(spec["model"])
    if spec.get("name") == "identity":
        return _resolve_original_model(task_cfg)
    raise ValueError(f"llama_server experiments require llama_model techniques, got {spec}")


def _technique_role(spec: dict[str, Any] | str, model_id: str, reference_model: str) -> str:
    if isinstance(spec, dict) and spec.get("role"):
        return str(spec["role"])
    if model_id == reference_model:
        return "reference"
    return "candidate"


def run_llama_experiment(cfg: dict[str, Any], task: LlamaServer) -> list[RunResult]:
    seed = int(cfg.get("seed", 42))
    output_dir = Path(cfg.get("output_dir", "results")) / str(cfg.get("name", "experiment"))
    output_dir.mkdir(parents=True, exist_ok=True)
    task_cfg = cfg.get("task", {})
    hardware = capture_hardware()
    versions = capture_versions()
    results: list[RunResult] = []
    baseline_metrics: MetricBundle | None = None
    techniques = list(cfg["techniques"])
    reference_model = _resolve_reference_model(task_cfg, techniques)
    transform_source = str(task_cfg.get("transform_source", "") or "")
    if transform_source:
        print(f"Transform source (on disk, not served): {transform_source}")

    ordered: list[dict[str, Any] | str] = []
    seen: set[str] = set()
    if reference_model:
        ordered.append({"name": "llama_model", "model": reference_model, "role": "reference"})
        seen.add(reference_model)
    for spec in techniques:
        model_id = _resolve_llama_model_id(spec, task_cfg)
        if model_id in seen:
            continue
        seen.add(model_id)
        ordered.append(spec)

    for spec in ordered:
        model_id = _resolve_llama_model_id(spec, task_cfg)
        role = _technique_role(spec, model_id, reference_model)
        technique_spec = spec if isinstance(spec, dict) else {"name": "llama_model", "model": model_id}
        if isinstance(technique_spec, dict) and "role" not in technique_spec:
            technique_spec = {**technique_spec, "role": role}
        technique = instantiate_technique(technique_spec)
        label = model_id if isinstance(technique, LlamaModel) else technique.name
        started = time.perf_counter()
        notes = ""
        try:
            metrics = _llama_metrics(task, model_id)
        except Exception as exc:  # noqa: BLE001
            notes = f"{type(exc).__name__}: {exc}"
            metrics = MetricBundle()
            print(f"[skip] {label}: {notes}")
        duration = time.perf_counter() - started
        if model_id == reference_model and notes == "":
            baseline_metrics = metrics
        _fill_relative_metrics(metrics, baseline_metrics, is_baseline=(model_id == reference_model and notes == ""))
        params = technique.describe() if hasattr(technique, "describe") else {"model": model_id, "role": role}
        result = RunResult(
            experiment=str(cfg.get("name")),
            task=task.name,
            technique=label,
            technique_params=params,
            metrics=metrics.as_dict(),
            hardware=hardware,
            versions=versions,
            seed=seed,
            duration_s=duration,
            notes=notes,
        )
        results.append(result)
        out_file = output_dir / f"{_slug(label)}.json"
        out_file.write_text(json.dumps(result.as_dict(), indent=2), encoding="utf-8")

    payload = [r.as_dict() for r in results]
    (output_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    floor = float(cfg.get("accuracy_floor", 0.95) or 0.95)
    markdown = render_markdown(
        payload,
        str(cfg.get("name")),
        transform_source=transform_source,
        reference_model=reference_model,
        floor=floor,
    )
    (output_dir / "summary.md").write_text(markdown, encoding="utf-8")
    print(format_table(payload, floor=floor))
    print(f"\nWrote {output_dir / 'summary.md'}")
    return results


def run_experiment(cfg: dict[str, Any]) -> list[RunResult]:
    task = _task_from_config(cfg)
    if isinstance(task, LlamaServer):
        return run_llama_experiment(cfg, task)

    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    device = _resolve_device(str(cfg.get("device", "cpu")))
    output_dir = Path(cfg.get("output_dir", "results")) / str(cfg.get("name", "experiment"))
    output_dir.mkdir(parents=True, exist_ok=True)

    model = task.build_model()
    if cfg.get("skip_train", True):
        model.eval()
    else:
        model = task.train(model, device)
    original = copy.deepcopy(model).cpu()

    latency_cfg = cfg.get("metrics", {}).get("latency", {})
    batch_size = int(latency_cfg.get("batch_size", cfg.get("batch_size", 4)))
    example = task.example_inputs(batch_size)
    task_cfg = cfg.get("task", {})
    ctx = EvalContext(
        device=device,
        seed=seed,
        batch_size=batch_size,
        example_inputs=example,
        model_name=str(task_cfg.get("model_name", getattr(task, "model_name", "")) or ""),
        trust_remote_code=bool(task_cfg.get("trust_remote_code", False)),
    )

    hardware = capture_hardware()
    versions = capture_versions()
    results: list[RunResult] = []
    baseline_metrics: MetricBundle | None = None

    techniques = list(cfg["techniques"])
    names = [t.get("name") if isinstance(t, dict) else str(t) for t in techniques]
    if "identity" not in names:
        techniques = [{"name": "identity"}, *techniques]

    for spec in techniques:
        technique = instantiate_technique(spec)
        candidate = copy.deepcopy(original)
        started = time.perf_counter()
        notes = ""
        try:
            compressed = technique.apply(candidate, ctx)
            eval_device = "cpu" if _cpu_bound(technique) else device
            metrics = evaluate_model(compressed, task, eval_device, example, latency_cfg)
            try:
                metrics.extra.update(measure_kl(original, compressed, example, eval_device))
            except Exception as exc:  # noqa: BLE001 — KL is a proxy, not the eval itself
                metrics.extra["kl_error"] = f"{type(exc).__name__}: {exc}"
            finally:
                original.cpu()
        except Exception as exc:  # noqa: BLE001 — experiments should not abort the suite
            notes = f"{type(exc).__name__}: {exc}"
            metrics = MetricBundle()
            print(f"[skip] {technique.name}: {notes}")
        duration = time.perf_counter() - started
        if technique.name == "identity" and notes == "":
            baseline_metrics = metrics
        _fill_relative_metrics(metrics, baseline_metrics, is_baseline=(technique.name == "identity" and notes == ""))
        result = RunResult(
            experiment=str(cfg.get("name")),
            task=task.name,
            technique=technique.name,
            technique_params=technique.describe(),
            metrics=metrics.as_dict(),
            hardware=hardware,
            versions=versions,
            seed=seed,
            duration_s=duration,
            notes=notes,
        )
        results.append(result)
        out_file = output_dir / f"{technique.name}.json"
        out_file.write_text(json.dumps(result.as_dict(), indent=2), encoding="utf-8")

    payload = [r.as_dict() for r in results]
    (output_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    floor = float(cfg.get("accuracy_floor", 0.95) or 0.95)
    markdown = render_markdown(payload, str(cfg.get("name")), floor=floor)
    (output_dir / "summary.md").write_text(markdown, encoding="utf-8")
    print(format_table(payload, floor=floor))
    print(f"\nWrote {output_dir / 'summary.md'}")
    return results
