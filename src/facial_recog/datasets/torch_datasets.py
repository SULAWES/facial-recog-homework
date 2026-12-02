from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset

from facial_recog.datasets.manifest import ImageRecord, read_manifest
from facial_recog.datasets.transforms import align_five_points, clahe_gray, resize_rgb
from facial_recog.preprocessing.face_geometry import load_geometry


def _rgb_tensor(image: np.ndarray, normalization: Literal["arcface", "imagenet"]) -> Tensor:
    contiguous = np.ascontiguousarray(image.transpose(2, 0, 1))
    tensor = torch.from_numpy(contiguous).float().div_(255.0)
    if normalization == "arcface":
        return tensor.sub_(0.5).div_(0.5)
    if normalization == "imagenet":
        mean = tensor.new_tensor((0.485, 0.456, 0.406))[:, None, None]
        std = tensor.new_tensor((0.229, 0.224, 0.225))[:, None, None]
        return tensor.sub_(mean).div_(std)
    raise ValueError(f"Unsupported RGB normalization: {normalization}")


def _balanced_prefix(records: list[ImageRecord], limit: int) -> list[ImageRecord]:
    """Build a deterministic class-balanced subset for smoke tests."""
    buckets: dict[int, list[ImageRecord]] = defaultdict(list)
    for record in records:
        buckets[record.label].append(record)
    selected: list[ImageRecord] = []
    offset = 0
    labels = sorted(buckets)
    while len(selected) < limit:
        added = False
        for label in labels:
            if offset < len(buckets[label]):
                selected.append(buckets[label][offset])
                added = True
                if len(selected) == limit:
                    break
        if not added:
            break
        offset += 1
    return selected


class ManifestDataset(Dataset[tuple[Tensor, int]]):
    def __init__(
        self,
        root: str | Path,
        manifest: str | Path,
        split: str,
        *,
        limit: int | None = None,
    ) -> None:
        self.root = Path(root)
        self.records = read_manifest(manifest, split=split)
        if limit is not None:
            if limit <= 0:
                raise ValueError("limit must be positive")
            self.records = _balanced_prefix(self.records, limit)
        if not self.records:
            raise ValueError(f"No {split!r} records found in {manifest}")

    def __len__(self) -> int:
        return len(self.records)

    @property
    def class_counts(self) -> list[int]:
        counts = Counter(record.label for record in self.records)
        return [counts[index] for index in range(max(counts) + 1)]

    def _open(self, record: ImageRecord) -> Image.Image:
        with Image.open(self.root / record.path) as image:
            return image.convert("RGB")


class FaceIdentityDataset(ManifestDataset):
    def __init__(
        self,
        root: str | Path,
        manifest: str | Path,
        split: str,
        *,
        geometry_root: str | Path | None = None,
        input_size: int = 112,
        augment: bool = False,
        normalization: Literal["arcface", "imagenet"] = "arcface",
        missing_geometry: Literal["skip", "error", "unaligned"] = "skip",
        limit: int | None = None,
    ) -> None:
        super().__init__(root, manifest, split, limit=limit)
        self.geometry_root = Path(geometry_root) if geometry_root else None
        self.input_size = input_size
        self.augment = augment
        if normalization not in ("arcface", "imagenet"):
            raise ValueError(f"Unsupported RGB normalization: {normalization}")
        self.normalization = normalization
        self.missing_geometry = missing_geometry
        self.missing_geometry_count = 0
        if missing_geometry not in ("skip", "error", "unaligned"):
            raise ValueError(f"Unsupported missing-geometry policy: {missing_geometry}")
        if self.geometry_root is None and missing_geometry != "unaligned":
            raise ValueError("geometry_root is required unless missing_geometry='unaligned'")
        if self.geometry_root is not None:
            available: list[ImageRecord] = []
            missing: list[ImageRecord] = []
            for record in self.records:
                path = self.geometry_root / Path(record.path).with_suffix(".npz")
                (available if path.is_file() else missing).append(record)
            self.missing_geometry_count = len(missing)
            if missing and missing_geometry == "error":
                examples = ", ".join(record.path for record in missing[:5])
                raise FileNotFoundError(
                    f"Missing geometry for {len(missing)} samples; examples: {examples}"
                )
            if missing_geometry == "skip":
                self.records = available
                if not self.records:
                    raise ValueError("All samples were removed by missing-geometry filtering")

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        record = self.records[index]
        image = self._open(record)
        if self.geometry_root is not None:
            geometry_path = self.geometry_root / Path(record.path).with_suffix(".npz")
            if geometry_path.is_file():
                geometry = load_geometry(geometry_path)
                array = align_five_points(image, geometry.five_points, self.input_size)
            elif self.missing_geometry == "unaligned":
                array = resize_rgb(image, (self.input_size, self.input_size))
            else:
                raise FileNotFoundError(f"Missing face geometry: {geometry_path}")
        else:
            array = resize_rgb(image, (self.input_size, self.input_size))
        if self.augment and torch.rand(()) < 0.5:
            array = np.flip(array, axis=1)
        return _rgb_tensor(array, self.normalization), record.label


class FER2013Dataset(ManifestDataset):
    def __init__(
        self,
        root: str | Path,
        manifest: str | Path,
        split: str,
        *,
        input_size: int = 48,
        augment: bool = False,
        random_erasing_probability: float = 0.25,
        horizontal_flip_probability: float = 0.5,
        translation_ratio: float = 0.0,
        clahe_clip_limit: float = 2.0,
        clahe_tile_grid_size: tuple[int, int] = (8, 8),
        limit: int | None = None,
    ) -> None:
        super().__init__(root, manifest, split, limit=limit)
        self.input_size = input_size
        self.augment = augment
        self.random_erasing_probability = random_erasing_probability
        self.horizontal_flip_probability = horizontal_flip_probability
        self.translation_ratio = translation_ratio
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_tile_grid_size = clahe_tile_grid_size
        for name, value in (
            ("random_erasing_probability", random_erasing_probability),
            ("horizontal_flip_probability", horizontal_flip_probability),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be within [0, 1]")
        if not 0.0 <= translation_ratio < 0.5:
            raise ValueError("translation_ratio must be within [0, 0.5)")
        if clahe_clip_limit <= 0:
            raise ValueError("clahe_clip_limit must be positive")
        if len(clahe_tile_grid_size) != 2 or any(value <= 0 for value in clahe_tile_grid_size):
            raise ValueError("clahe_tile_grid_size must contain two positive integers")

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        record = self.records[index]
        gray = clahe_gray(
            self._open(record),
            size=(self.input_size, self.input_size),
            clip_limit=self.clahe_clip_limit,
            tile_grid_size=self.clahe_tile_grid_size,
        )
        if self.augment and self.translation_ratio > 0:
            gray = self._random_translate(gray, self.translation_ratio)
        if self.augment and torch.rand(()) < self.horizontal_flip_probability:
            gray = np.flip(gray, axis=1)
        tensor = torch.from_numpy(np.ascontiguousarray(gray[None])).float().div_(127.5).sub_(1.0)
        if self.augment and torch.rand(()) < self.random_erasing_probability:
            self._random_erase(tensor)
        return tensor, record.label

    @staticmethod
    def _random_translate(image: np.ndarray, ratio: float) -> np.ndarray:
        height, width = image.shape
        padding_y = max(1, round(height * ratio))
        padding_x = max(1, round(width * ratio))
        padded = np.pad(image, ((padding_y, padding_y), (padding_x, padding_x)), mode="reflect")
        top = int(torch.randint(0, 2 * padding_y + 1, ()).item())
        left = int(torch.randint(0, 2 * padding_x + 1, ()).item())
        return padded[top : top + height, left : left + width]

    @staticmethod
    def _random_erase(tensor: Tensor) -> None:
        _, height, width = tensor.shape
        area = height * width
        for _ in range(10):
            target = float(torch.empty(()).uniform_(0.02, 0.20)) * area
            ratio = float(torch.empty(()).uniform_(0.5, 2.0))
            erase_height = round(np.sqrt(target * ratio))
            erase_width = round(np.sqrt(target / ratio))
            if erase_height < height and erase_width < width:
                top = int(torch.randint(0, height - erase_height + 1, ()).item())
                left = int(torch.randint(0, width - erase_width + 1, ()).item())
                tensor[:, top : top + erase_height, left : left + erase_width] = 0.0
                return
