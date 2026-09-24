from __future__ import annotations

import platform
from typing import Any

import torch

from isoquant import __version__


def capture_hardware() -> dict[str, Any]:
    cuda = torch.cuda.is_available()
    mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "cuda_available": cuda,
        "mps_available": mps,
        "quantized_engine": str(getattr(torch.backends, "quantized", None) and torch.backends.quantized.engine),
    }
    if cuda:
        info["cuda_device"] = torch.cuda.get_device_name(0)
        info["cuda_capability"] = ".".join(str(x) for x in torch.cuda.get_device_capability(0))
    return info


def capture_versions() -> dict[str, Any]:
    versions: dict[str, Any] = {
        "isoquant": __version__,
        "torch": torch.__version__,
    }
    try:
        import torchvision

        versions["torchvision"] = torchvision.__version__
    except ImportError:
        versions["torchvision"] = None
    try:
        import transformers

        versions["transformers"] = transformers.__version__
    except ImportError:
        versions["transformers"] = None
    try:
        import torchao

        versions["torchao"] = getattr(torchao, "__version__", "present")
    except ImportError:
        versions["torchao"] = None
    return versions
