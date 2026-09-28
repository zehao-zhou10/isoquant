"""Isoquant: push the LLM intelligence/size Pareto frontier via compression and/or editing."""

from isoquant.registry import list_tasks, list_techniques, register
from isoquant.techniques.base import Technique

__version__ = "0.2.0"
__all__ = ["Technique", "list_tasks", "list_techniques", "register", "__version__"]
