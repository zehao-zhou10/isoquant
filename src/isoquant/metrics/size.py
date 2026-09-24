from __future__ import annotations

import io
from typing import Any

import torch
import torch.nn as nn


def _walk_tensors(obj: Any, prefix: str = "") -> list[tuple[str, torch.Tensor]]:
    """Flatten tensors out of state_dict values, including quantized packed tuples."""
    found: list[tuple[str, torch.Tensor]] = []
    if torch.is_tensor(obj):
        found.append((prefix, obj))
    elif isinstance(obj, dict):
        for key, value in obj.items():
            child = f"{prefix}.{key}" if prefix else str(key)
            found.extend(_walk_tensors(value, child))
    elif isinstance(obj, (list, tuple)):
        for index, value in enumerate(obj):
            found.extend(_walk_tensors(value, f"{prefix}.{index}"))
    return found


def _is_weight_tensor(name: str, tensor: torch.Tensor) -> bool:
    if not torch.is_tensor(tensor):
        return False
    if any(skip in name for skip in ("running_mean", "running_var", "num_batches_tracked")):
        return False
    if tensor.is_quantized or tensor.dtype in (torch.qint8, torch.quint8, torch.int8, torch.uint8):
        return True
    return any(part in name for part in ("weight", "bias", "packed"))


def _numel_and_nonzero(tensor: torch.Tensor) -> tuple[int, int]:
    if tensor.is_quantized:
        deq = tensor.dequantize()
        numel = int(deq.numel())
        nonzero = int(torch.count_nonzero(deq).item())
        return numel, nonzero
    if tensor.dtype in (torch.int8, torch.uint8, torch.qint8, torch.quint8):
        numel = int(tensor.numel())
        nonzero = int(torch.count_nonzero(tensor.cpu().int()).item())
        return numel, nonzero
    if tensor.is_floating_point():
        numel = int(tensor.numel())
        nonzero = int(torch.count_nonzero(tensor.detach()).item())
        return numel, nonzero
    return int(tensor.numel()), int(tensor.numel())


def _dtype_bytes(dtype: torch.dtype, quantized: bool) -> int:
    if quantized or dtype in (torch.qint8, torch.quint8, torch.int8, torch.uint8):
        return 1
    if dtype == torch.float16 or dtype == torch.bfloat16:
        return 2
    if dtype == torch.float64:
        return 8
    return 4


def measure_size(model: nn.Module) -> dict[str, Any]:
    """Parameter counts, sparsity, and byte estimates independent of file format."""
    num_params = 0
    num_nonzero = 0
    quantized_weight_bytes = 0
    dense_fp32_bytes = 0
    actual_weight_bytes = 0
    saw_quant = False

    for name, tensor in _walk_tensors(model.state_dict()):
        if not _is_weight_tensor(name, tensor):
            continue
        numel, nonzero = _numel_and_nonzero(tensor)
        num_params += numel
        num_nonzero += nonzero
        dense_fp32_bytes += numel * 4
        quantized = bool(tensor.is_quantized) or tensor.dtype in (
            torch.qint8,
            torch.quint8,
            torch.int8,
            torch.uint8,
        )
        if quantized:
            saw_quant = True
        bytes_per = _dtype_bytes(tensor.dtype, quantized)
        actual_weight_bytes += numel * bytes_per
        quantized_weight_bytes += numel * bytes_per

    state_buf = io.BytesIO()
    torch.save(model.state_dict(), state_buf)
    state_dict_bytes = state_buf.tell()

    sparsity = 1.0 - (num_nonzero / num_params) if num_params else 0.0
    # CSR-ish: values (fp32) + col idx (int32) + row ptr (int32 * rows estimate)
    sparse_csr_estimate_bytes = int(num_nonzero * 4 + num_nonzero * 4 + num_params**0.5 * 4)

    return {
        "num_params": num_params,
        "num_nonzero": num_nonzero,
        "sparsity": sparsity,
        "state_dict_bytes": state_dict_bytes,
        "dense_fp32_bytes": dense_fp32_bytes,
        "sparse_csr_estimate_bytes": sparse_csr_estimate_bytes,
        "quantized_weight_bytes": quantized_weight_bytes if saw_quant else None,
        "actual_weight_bytes": actual_weight_bytes,
    }
