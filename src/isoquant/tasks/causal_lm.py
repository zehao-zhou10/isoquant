from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from isoquant.registry import register
from isoquant.tasks.base import Task


class _TokenBlockDataset(Dataset):
    def __init__(self, blocks: torch.Tensor) -> None:
        self.blocks = blocks

    def __len__(self) -> int:
        return int(self.blocks.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ids = self.blocks[idx]
        return {"input_ids": ids, "labels": ids.clone()}


def _require_transformers() -> None:
    try:
        import transformers  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "LLM tasks require transformers. Install with `pip install isoquant`."
        ) from exc


@register("task")
class CausalLM(Task):
    """Load a Hugging Face causal LM and score it with validation perplexity.

    Use `skip_train: true` in the experiment YAML — compression is applied to a
    pretrained checkpoint, not a freshly trained model.
    """

    name = "causal_lm"

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3.8-27B",
        dataset_name: str = "wikitext",
        dataset_config: str = "wikitext-2-raw-v1",
        split: str = "validation",
        max_length: int = 128,
        batch_size: int = 4,
        max_eval_batches: int = 25,
        eval_samples: int = 512,
        trust_remote_code: bool = False,
    ) -> None:
        super().__init__(
            model_name=model_name,
            dataset_name=dataset_name,
            dataset_config=dataset_config,
            split=split,
            max_length=max_length,
            batch_size=batch_size,
            max_eval_batches=max_eval_batches,
            eval_samples=eval_samples,
            trust_remote_code=trust_remote_code,
        )
        self.model_name = model_name
        self.dataset_name = dataset_name
        self.dataset_config = dataset_config
        self.split = split
        self.max_length = max_length
        self.batch_size = batch_size
        self.max_eval_batches = max_eval_batches
        self.eval_samples = eval_samples
        self.trust_remote_code = trust_remote_code
        self._tokenizer = None
        self._eval_loader: DataLoader | None = None

    def _tokenizer_obj(self):
        if self._tokenizer is None:
            _require_transformers()
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=self.trust_remote_code,
            )
            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token
        return self._tokenizer

    def _eval_dataloader(self, batch_size: int) -> DataLoader:
        if self._eval_loader is not None and batch_size == self.batch_size:
            return self._eval_loader
        _require_transformers()
        from datasets import load_dataset

        tokenizer = self._tokenizer_obj()
        raw = load_dataset(self.dataset_name, self.dataset_config, split=self.split)
        text = "\n\n".join(raw["text"][: self.eval_samples])
        enc = tokenizer(text, return_tensors="pt")
        ids = enc["input_ids"][0]
        if ids.numel() <= self.max_length + 1:
            raise RuntimeError(
                f"Not enough tokens ({ids.numel()}) for max_length={self.max_length}"
            )
        blocks = ids.unfold(0, self.max_length + 1, self.max_length // 2)
        loader = DataLoader(_TokenBlockDataset(blocks), batch_size=batch_size, shuffle=False)
        if batch_size == self.batch_size:
            self._eval_loader = loader
        return loader

    def dataloader(self, split: str, batch_size: int) -> DataLoader:
        if split != "eval":
            raise ValueError("causal_lm only supports eval split")
        return self._eval_dataloader(batch_size)

    def build_model(self) -> nn.Module:
        _require_transformers()
        from transformers import AutoModelForCausalLM

        return AutoModelForCausalLM.from_pretrained(
            self.model_name,
            trust_remote_code=self.trust_remote_code,
        )

    def train(self, model: nn.Module, device: str) -> nn.Module:
        model = model.to(device)
        model.eval()
        return model

    @torch.no_grad()
    def evaluate(self, model: nn.Module, device: str) -> dict[str, float]:
        model = model.to(device)
        model.eval()
        loader = self._eval_dataloader(self.batch_size)
        total_loss = 0.0
        total_tokens = 0
        for i, batch in enumerate(loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            n = int(batch["labels"].numel())
            total_loss += float(out.loss.item()) * n
            total_tokens += n
            if i + 1 >= self.max_eval_batches:
                break
        mean_loss = total_loss / max(total_tokens, 1)
        perplexity = math.exp(min(mean_loss, 20.0))
        return {
            "perplexity": perplexity,
            "loss": mean_loss,
            # Higher-is-better score used by Pareto / retention helpers.
            "quality_score": 1.0 / max(perplexity, 1e-6),
        }

    def example_inputs(self, batch_size: int = 4) -> dict[str, torch.Tensor]:
        batch = next(iter(self._eval_dataloader(batch_size)))
        batch.pop("labels", None)
        return batch
