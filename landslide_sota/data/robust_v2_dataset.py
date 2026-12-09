"""PyTorch dataset utilities for Robust Cross-Source Dataset Protocol v2."""
from __future__ import annotations

from collections import defaultdict
from typing import Iterator

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler


class RobustWindowDataset(Dataset):
    """Variable-length point-window dataset backed by ``processed_dataset.pt``."""

    def __init__(self, dataset: dict, experiment: str, split: str, normalize: bool = True):
        self.dataset = dataset
        self.experiment = experiment
        self.split = split
        self.indices = np.asarray(dataset["splits"][experiment][split], dtype=np.int64)
        self.samples = dataset["samples"]
        self.normalize = bool(normalize)
        stats = dataset["normalization"][experiment]
        self.median = np.asarray(stats["median"], dtype=np.float32)
        self.scale = np.asarray(stats["scale"], dtype=np.float32)

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, item: int) -> dict:
        sample_index = int(self.indices[item])
        source_index = int(self.samples["source_index"][sample_index])
        point_id = int(self.samples["point_id"][sample_index])
        start = int(self.samples["start_index"][sample_index])
        end = int(self.samples["end_index"][sample_index])
        feature = self.dataset["cases"][source_index]["feature_tensor"][start : end + 1, point_id].astype(
            np.float32, copy=True
        )
        finite_mask = np.isfinite(feature)
        if self.normalize:
            feature = (feature - self.median[None, :]) / self.scale[None, :]
        feature = np.where(np.isfinite(feature), feature, 0.0).astype(np.float32)
        return {
            "sample_index": sample_index,
            "x": torch.from_numpy(feature),
            "observed_mask": torch.from_numpy(finite_mask.astype(np.bool_)),
            "y_binary": torch.from_numpy(self.samples["y_binary"][sample_index].astype(np.float32)),
            "y_stage": torch.tensor(int(self.samples["y_stage"][sample_index]), dtype=torch.long),
            "y_tte": torch.tensor(float(self.samples["y_tte"][sample_index]), dtype=torch.float32),
            "y_log_tte": torch.tensor(float(self.samples["y_log_tte"][sample_index]), dtype=torch.float32),
            "warning_loss_mask": torch.tensor(bool(self.samples["warning_loss_mask"][sample_index])),
            "source_index": torch.tensor(source_index, dtype=torch.long),
            "point_id": torch.tensor(point_id, dtype=torch.long),
            "window_type": str(self.samples["window_type"][sample_index]),
        }


def robust_window_collate(batch: list[dict]) -> dict:
    """Left-pad variable-length windows so the anchor/current time is last."""
    max_len = max(item["x"].shape[0] for item in batch)
    feature_count = batch[0]["x"].shape[1]
    x = torch.zeros(len(batch), max_len, feature_count, dtype=torch.float32)
    observed = torch.zeros(len(batch), max_len, feature_count, dtype=torch.bool)
    padding_mask = torch.ones(len(batch), max_len, dtype=torch.bool)
    for row, item in enumerate(batch):
        length = item["x"].shape[0]
        x[row, -length:] = item["x"]
        observed[row, -length:] = item["observed_mask"]
        padding_mask[row, -length:] = False
    return {
        "sample_index": torch.tensor([item["sample_index"] for item in batch], dtype=torch.long),
        "x": x,
        "observed_mask": observed,
        "padding_mask": padding_mask,
        "y_binary": torch.stack([item["y_binary"] for item in batch]),
        "y_stage": torch.stack([item["y_stage"] for item in batch]),
        "y_tte": torch.stack([item["y_tte"] for item in batch]),
        "y_log_tte": torch.stack([item["y_log_tte"] for item in batch]),
        "warning_loss_mask": torch.stack([item["warning_loss_mask"] for item in batch]),
        "source_index": torch.stack([item["source_index"] for item in batch]),
        "point_id": torch.stack([item["point_id"] for item in batch]),
        "window_type": [item["window_type"] for item in batch],
    }


class HierarchicalWindowSampler(Sampler[int]):
    """Source -> event -> stage -> point -> window balanced sampler.

    The sampler returns dataset-local row indices for a ``RobustWindowDataset``.
    It avoids letting a high-cadence source or a dense spatial point dominate an
    epoch simply because it contributes more overlapping windows.
    """

    def __init__(
        self,
        dataset: RobustWindowDataset,
        num_samples: int | None = None,
        seed: int = 42,
        max_windows_per_point: int | None = None,
    ):
        self.dataset = dataset
        self.samples = dataset.samples
        self.num_samples = int(num_samples or len(dataset))
        self.seed = int(seed)
        self.max_windows_per_point = max_windows_per_point
        self.epoch = 0
        self.tree = self._build_tree()

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _build_tree(self):
        tree = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
        for local_index, sample_index in enumerate(self.dataset.indices):
            sample_index = int(sample_index)
            source = str(self.samples["source_id"][sample_index])
            event = str(self.samples["event_id"][sample_index])
            stage = int(self.samples["y_stage"][sample_index])
            point = int(self.samples["point_id"][sample_index])
            tree[source][event][stage][point].append(local_index)
        return tree

    @staticmethod
    def _choice(rng: np.random.Generator, values):
        values = list(values)
        return values[int(rng.integers(0, len(values)))]

    def __iter__(self) -> Iterator[int]:
        rng = np.random.default_rng(self.seed + 1009 * self.epoch)
        sources = list(self.tree.keys())
        for _ in range(self.num_samples):
            source = self._choice(rng, sources)
            event = self._choice(rng, self.tree[source].keys())
            stage = self._choice(rng, self.tree[source][event].keys())
            point = self._choice(rng, self.tree[source][event][stage].keys())
            windows = self.tree[source][event][stage][point]
            if self.max_windows_per_point and len(windows) > self.max_windows_per_point:
                chosen_pool = rng.choice(windows, size=self.max_windows_per_point, replace=False)
                yield int(chosen_pool[int(rng.integers(0, len(chosen_pool)))])
            else:
                yield int(windows[int(rng.integers(0, len(windows)))])

    def __len__(self) -> int:
        return self.num_samples

