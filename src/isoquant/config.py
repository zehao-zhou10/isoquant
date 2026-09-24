from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Config {path} must be a mapping")
    data.setdefault("name", path.stem)
    data.setdefault("seed", 42)
    data.setdefault("device", "cpu")
    data.setdefault("output_dir", "results")
    if "task" not in data:
        raise ValueError("Config must include a 'task' section")
    if "techniques" not in data or not data["techniques"]:
        raise ValueError("Config must include a non-empty 'techniques' list")
    return data
