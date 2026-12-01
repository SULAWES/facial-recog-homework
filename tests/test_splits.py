from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from facial_recog.preprocessing.splits import (
    assert_no_cluster_leakage,
    build_pins_records,
    hamming_distance,
    perceptual_hash,
)


def _write_pattern(path: Path, offset: int) -> None:
    grid_y, grid_x = np.mgrid[:48, :48]
    values = ((grid_x * 5 + grid_y * 3 + offset) % 255).astype(np.uint8)
    image = np.stack((values, np.roll(values, 3, axis=0), np.roll(values, 5, axis=1)), axis=-1)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path)


def test_identical_images_share_phash(tmp_path: Path) -> None:
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    _write_pattern(first, 10)
    second.write_bytes(first.read_bytes())
    assert hamming_distance(perceptual_hash(first), perceptual_hash(second)) == 0


def test_pins_split_keeps_duplicate_cluster_together(tmp_path: Path) -> None:
    identity = tmp_path / "pins_A"
    for index in range(8):
        _write_pattern(identity / f"{index}.png", index * 19)
    duplicate = identity / "duplicate.png"
    duplicate.write_bytes((identity / "0.png").read_bytes())
    records = build_pins_records(tmp_path, seed=11)
    assert_no_cluster_leakage(records)
    zero = next(record for record in records if record.path.endswith("0.png"))
    copied = next(record for record in records if record.path.endswith("duplicate.png"))
    assert zero.cluster == copied.cluster
    assert zero.split == copied.split
