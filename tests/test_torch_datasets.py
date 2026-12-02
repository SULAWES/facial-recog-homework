from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from facial_recog.datasets import torch_datasets
from facial_recog.datasets.manifest import ImageRecord, write_manifest
from facial_recog.datasets.torch_datasets import FER2013Dataset, _balanced_prefix


def test_smoke_limit_is_class_balanced() -> None:
    records = [
        ImageRecord(path=f"{label}/{index}.png", split="train", label=label, class_name=str(label))
        for label in range(4)
        for index in range(5)
    ]
    selected = _balanced_prefix(records, 10)
    counts = Counter(record.label for record in selected)
    assert len(selected) == 10
    assert set(counts) == {0, 1, 2, 3}
    assert max(counts.values()) - min(counts.values()) <= 1


def test_fer_dataset_passes_configured_clahe_parameters(tmp_path: Path, monkeypatch) -> None:
    image_path = tmp_path / "images/happy/sample.png"
    image_path.parent.mkdir(parents=True)
    Image.fromarray(np.full((48, 48), 127, dtype=np.uint8)).save(image_path)
    manifest_path = tmp_path / "splits.csv"
    write_manifest(manifest_path, [ImageRecord("happy/sample.png", "train", 0, "happy")])
    observed: dict[str, object] = {}

    def fake_clahe(image, *, size, clip_limit, tile_grid_size):
        observed.update(
            size=size,
            clip_limit=clip_limit,
            tile_grid_size=tile_grid_size,
        )
        return np.zeros(size, dtype=np.uint8)

    monkeypatch.setattr(torch_datasets, "clahe_gray", fake_clahe)
    dataset = FER2013Dataset(
        tmp_path / "images",
        manifest_path,
        "train",
        clahe_clip_limit=3.5,
        clahe_tile_grid_size=(4, 6),
    )
    dataset[0]
    assert observed == {
        "size": (48, 48),
        "clip_limit": 3.5,
        "tile_grid_size": (4, 6),
    }
