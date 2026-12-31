"""Training data: loading the splits, choosing the batches and turning rows into tensors.

`BatchSampler` and the negative sampling of `Collator` follow LightOn's mLateOn fine-tuning script (Apache-2.0):
https://github.com/lightonai/mdenseon-mlateon/blob/b0db47a48f969d825446668b5b17bfc27a359fc1/scripts/finetune/multilingual_late_interaction.py
"""

from __future__ import annotations

import itertools
import logging
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset, DatasetDict, load_dataset, load_from_disk
from sentence_transformers.sampler import MultiDatasetDefaultBatchSampler

from train.packing import pack_columns

logger = logging.getLogger(__name__)


def load_splits(data_dir: str | Path, names: list[str] | None = None) -> DatasetDict:
    """Every split (sub-folder) of `data_dir`: Parquet files, as on the Hub, or a folder written by `save_to_disk`.
    Columns: query, positive, negative_0 ... negative_6.
    """
    data_dir = Path(data_dir)
    names = names or sorted(
        p.name
        for p in data_dir.iterdir()
        if p.is_dir() and (any(p.glob("*.parquet")) or (p / "dataset_info.json").exists())
    )
    if not names:
        raise SystemExit(f"no training splits in {data_dir}")

    def load(folder: Path) -> Dataset:
        files = sorted(map(str, folder.glob("*.parquet")))
        return load_dataset("parquet", data_files=files, split="train") if files else load_from_disk(str(folder))

    return DatasetDict({name: load(data_dir / name) for name in names})


class BatchSampler(MultiDatasetDefaultBatchSampler):
    """Every batch comes from one split, drawn with probability proportional to size ** alpha.

    alpha = 1 follows the sizes, 0.5 smooths towards the small splits, 0 is uniform. An exhausted split is reshuffled.
    """

    def __init__(self, dataset, batch_samplers, alpha: float = 0.5, generator=None, seed: int = 0) -> None:
        super().__init__(dataset, batch_samplers, generator, seed)
        weights = [len(split) ** alpha for split in self.dataset.datasets]
        self.sampling_probs = [weight / sum(weights) for weight in weights]

    def __iter__(self):
        self.generator.manual_seed(self.seed + self.epoch)
        offsets = [0] + list(itertools.accumulate(len(dataset) for dataset in self.dataset.datasets))
        iterators = [iter(sampler) for sampler in self.batch_samplers]
        resets = [0] * len(self.batch_samplers)
        probs = torch.tensor(self.sampling_probs, dtype=torch.float32)
        emitted = 0
        while emitted < len(self) and float(probs.sum()) > 0.0:
            index = torch.multinomial(probs, num_samples=1, replacement=True, generator=self.generator).item()
            batch = next(iterators[index], None)
            if batch is None:
                resets[index] += 1
                iterators[index] = self._restart(index, resets[index])
                batch = next(iterators[index], None)
            if batch is None:
                logger.warning("split %d yields no batches, leaving it out", index)
                probs[index] = 0.0
                continue
            emitted += 1
            yield [i + offsets[index] for i in batch]

    def _restart(self, index: int, reset_count: int):
        sampler = self.batch_samplers[index]
        inner = getattr(sampler, "sampler", None)
        if hasattr(inner, "generator"):
            inner.generator.manual_seed(self.seed + self.epoch * 100000 + reset_count)
        elif hasattr(inner, "set_epoch"):
            inner.set_epoch(self.epoch * 100000 + reset_count)
        return iter(sampler)

    def __len__(self) -> int:
        return sum(len(sampler) for sampler in self.batch_samplers)


class Collator:
    """Rows -> tensors: samples `num_negatives` of the stored negatives, adds the prompts, tokenizes every column to
    the model's query or document length and, with `pack`, prepares the padding-free encoding (train/packing.py).
    """

    valid_label_columns: list[str] = []  # read by sentence-transformers; the contrastive loss needs no labels

    def __init__(
        self, tokenize_fn: Callable, num_negatives: int = 7, prompts: dict[str, str] | None = None, pack: bool = True
    ) -> None:
        self.tokenize_fn, self.num_negatives, self.pack = tokenize_fn, num_negatives, pack
        self.prompts = {"query": "", "document": "", **(prompts or {})}

    def __call__(self, rows: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        batch: dict[str, Any] = {"return_loss": True}
        columns = list(rows[0])
        if "dataset_name" in columns:
            columns.remove("dataset_name")
            batch["dataset_name"] = rows[0]["dataset_name"]
        negatives = [c for c in columns if c.startswith("negative_")]
        negatives = random.sample(negatives, min(self.num_negatives, len(negatives))) if negatives else []
        columns = [c for c in columns if not c.startswith("negative_")] + negatives
        for column in columns:
            is_query = column == "query"
            prompt = self.prompts["query" if is_query else "document"]
            tokens = self.tokenize_fn([prompt + row[column] for row in rows], is_query=is_query, pad=True)
            batch.update({f"{column}_{key}": value for key, value in tokens.items()})
        if self.pack:
            pack_columns(batch, columns)
        return batch
