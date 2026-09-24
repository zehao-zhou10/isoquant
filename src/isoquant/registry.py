from __future__ import annotations

from typing import Any, Callable, TypeVar

T = TypeVar("T")

_TECHNIQUES: dict[str, type] = {}
_TASKS: dict[str, type] = {}


def register(kind: str, name: str | None = None) -> Callable[[type[T]], type[T]]:
    """Register a technique or task class.

    @register("technique")
    class MyQuant(Technique):
        name = "my_quant"
    """

    def decorator(cls: type[T]) -> type[T]:
        key = name or getattr(cls, "name", None) or cls.__name__
        key = str(key)
        if kind == "technique":
            _TECHNIQUES[key] = cls
        elif kind == "task":
            _TASKS[key] = cls
        else:
            raise ValueError(f"Unknown registry kind: {kind}")
        return cls

    return decorator


def get_technique(name: str) -> type:
    _ensure_builtins()
    if name not in _TECHNIQUES:
        known = ", ".join(sorted(_TECHNIQUES)) or "(none)"
        raise KeyError(f"Unknown technique '{name}'. Available: {known}")
    return _TECHNIQUES[name]


def get_task(name: str) -> type:
    _ensure_builtins()
    if name not in _TASKS:
        known = ", ".join(sorted(_TASKS)) or "(none)"
        raise KeyError(f"Unknown task '{name}'. Available: {known}")
    return _TASKS[name]


def list_techniques() -> list[str]:
    _ensure_builtins()
    return sorted(_TECHNIQUES)


def list_tasks() -> list[str]:
    _ensure_builtins()
    return sorted(_TASKS)


def instantiate_technique(spec: dict[str, Any] | str) -> Any:
    if isinstance(spec, str):
        spec = {"name": spec}
    spec = dict(spec)
    name = spec.pop("name")
    cls = get_technique(name)
    return cls(**spec)


_loaded = False


def _ensure_builtins() -> None:
    global _loaded
    if _loaded:
        return
    # Import side-effect registration. Keep this list exhaustive.
    from isoquant import tasks as _tasks  # noqa: F401
    from isoquant import techniques as _techniques  # noqa: F401

    _loaded = True
