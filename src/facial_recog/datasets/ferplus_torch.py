"""Use the existing M3 image pipeline verbatim, replacing its hard supervision."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.utils.data import Dataset

from facial_recog.datasets.ferplus import SAMPLES, fer_data, load_samples
from facial_recog.datasets.torch_datasets import FER2013Dataset


class FERPlusDataset(Dataset[tuple[Tensor, Tensor]]):
    def __init__(self, config: dict, split: str) -> None:
        self.rows, self.distributions = load_samples(split)
        self.targets = torch.as_tensor(self.distributions, dtype=torch.float32)
        pre = config["preprocessing"]
        self.images = FER2013Dataset(
            fer_data()["root"], SAMPLES, split,
            input_size=config["model"]["input_size"][0],
            augment=split == "train",
            clahe_clip_limit=pre["clahe_clip_limit"],
            clahe_tile_grid_size=tuple(pre["clahe_tile_grid_size"]),
            **config["augmentation"],
        )
        for row, record in zip(self.rows, self.images.records, strict=True):
            if record.path != row["path"] or record.label != int(row["label"]):
                raise ValueError("Mismatched FER+ image/target order")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        image, _ = self.images[index]
        return image, self.targets[index]
