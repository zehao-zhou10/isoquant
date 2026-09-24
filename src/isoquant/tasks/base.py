from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Iterator

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


class Task(ABC):
    """A model + dataset pair the harness can train, compress, and score."""

    name: str = "task"

    def __init__(self, **params: Any) -> None:
        self.params = params

    @abstractmethod
    def build_model(self) -> nn.Module:
        raise NotImplementedError

    @abstractmethod
    def train(self, model: nn.Module, device: str) -> nn.Module:
        """Return a model that is ready to compress. May be a no-op."""
        raise NotImplementedError

    @abstractmethod
    def evaluate(self, model: nn.Module, device: str) -> dict[str, float]:
        raise NotImplementedError

    @abstractmethod
    def example_inputs(self, batch_size: int = 8) -> torch.Tensor:
        raise NotImplementedError

    def latency_loader(self, batch_size: int) -> Iterator[torch.Tensor]:
        raise NotImplementedError

    def dataloader(self, split: str, batch_size: int) -> DataLoader:
        raise NotImplementedError
