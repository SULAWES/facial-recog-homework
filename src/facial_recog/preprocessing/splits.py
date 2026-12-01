from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from facial_recog.datasets.manifest import ImageRecord

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def image_paths(root: str | Path) -> list[Path]:
    base = Path(root)
    return sorted(path for path in base.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)


def _dct_matrix(size: int) -> np.ndarray:
    coordinates = np.arange(size, dtype=np.float64)
    frequencies = coordinates[:, None]
    matrix = np.cos(np.pi * (2 * coordinates + 1) * frequencies / (2 * size))
    matrix[0] *= np.sqrt(1 / size)
    matrix[1:] *= np.sqrt(2 / size)
    return matrix


_DCT_32 = _dct_matrix(32)


def perceptual_hash(path: str | Path, hash_size: int = 8) -> int:
    """Compute a 64-bit pHash without a SciPy dependency."""
    if hash_size != 8:
        raise ValueError("The manifest format currently requires an 8x8 (64-bit) pHash")
    with Image.open(path) as image:
        pixels = np.asarray(
            image.convert("L").resize((32, 32), Image.Resampling.LANCZOS),
            dtype=np.float64,
        )
    coefficients = _DCT_32 @ pixels @ _DCT_32.T
    low_frequency = coefficients[:hash_size, :hash_size].copy()
    values = low_frequency.ravel()
    threshold = np.median(values[1:])
    bits = values >= threshold
    result = 0
    for bit in bits:
        result = (result << 1) | int(bit)
    return result


def hamming_distance(left: int, right: int) -> int:
    return (left ^ right).bit_count()


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parents = list(range(size))

    def find(self, item: int) -> int:
        while self.parents[item] != item:
            self.parents[item] = self.parents[self.parents[item]]
            item = self.parents[item]
        return item

    def union(self, left: int, right: int) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parents[right_root] = left_root


def phash_clusters(hashes: list[int], threshold: int = 4) -> list[int]:
    """Single-link cluster within one identity, preventing near-duplicate leakage."""
    groups = _UnionFind(len(hashes))
    for left in range(len(hashes)):
        for right in range(left + 1, len(hashes)):
            if hamming_distance(hashes[left], hashes[right]) <= threshold:
                groups.union(left, right)
    root_to_cluster: dict[int, int] = {}
    output: list[int] = []
    for item in range(len(hashes)):
        root = groups.find(item)
        root_to_cluster.setdefault(root, len(root_to_cluster))
        output.append(root_to_cluster[root])
    return output


def _assign_clusters(
    cluster_sizes: dict[int, int],
    ratios: tuple[float, float, float],
    seed: int,
) -> dict[int, str]:
    """Greedily place whole clusters near the requested per-identity sample ratios."""
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError(f"Split ratios must sum to one; got {ratios}")
    split_names = ("train", "val", "test")
    total = sum(cluster_sizes.values())
    targets = {name: total * ratio for name, ratio in zip(split_names, ratios, strict=True)}
    counts = dict.fromkeys(split_names, 0)
    items = list(cluster_sizes.items())
    random.Random(seed).shuffle(items)
    items.sort(key=lambda pair: pair[1], reverse=True)
    assignments: dict[int, str] = {}
    for cluster, size in items:
        destination = min(
            split_names,
            key=lambda name: (
                (counts[name] + size - targets[name]) / max(targets[name], 1),
                counts[name],
            ),
        )
        assignments[cluster] = destination
        counts[destination] += size
    return assignments


def build_pins_records(
    root: str | Path,
    *,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    hamming_threshold: int = 4,
    seed: int = 20261202,
) -> list[ImageRecord]:
    base = Path(root).resolve()
    class_directories = sorted(path for path in base.iterdir() if path.is_dir())
    records: list[ImageRecord] = []
    for label, directory in enumerate(class_directories):
        paths = sorted(
            path for path in directory.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES
        )
        hashes = [perceptual_hash(path) for path in paths]
        clusters = phash_clusters(hashes, threshold=hamming_threshold)
        sizes: dict[int, int] = defaultdict(int)
        for cluster in clusters:
            sizes[cluster] += 1
        identity_seed = seed + int.from_bytes(
            hashlib.sha256(directory.name.encode("utf-8")).digest()[:4], "big"
        )
        assignments = _assign_clusters(dict(sizes), ratios, identity_seed)
        for path, phash, cluster in zip(paths, hashes, clusters, strict=True):
            records.append(
                ImageRecord(
                    path=path.relative_to(base).as_posix(),
                    split=assignments[cluster],
                    label=label,
                    class_name=directory.name,
                    cluster=f"{label}:{cluster}",
                    phash=f"{phash:016x}",
                )
            )
    return records


def build_celebahq_records(
    root: str | Path,
    *,
    train_size: int = 27000,
    seed: int = 20261202,
) -> list[ImageRecord]:
    base = Path(root).resolve()
    paths = image_paths(base)
    if train_size <= 0 or train_size >= len(paths):
        raise ValueError(f"train_size must be within (0, {len(paths)}); got {train_size}")
    shuffled = paths.copy()
    random.Random(seed).shuffle(shuffled)
    training = set(shuffled[:train_size])
    return [
        ImageRecord(
            path=path.relative_to(base).as_posix(),
            split="train" if path in training else "test",
            label=-1,
            class_name="unlabeled",
        )
        for path in paths
    ]


def build_fer_records(
    root: str | Path,
    *,
    classes: list[str],
    train_ratio: float = 0.90,
    seed: int = 20261202,
) -> list[ImageRecord]:
    base = Path(root).resolve()
    records: list[ImageRecord] = []
    for label, class_name in enumerate(classes):
        train_paths = image_paths(base / "train" / class_name)
        shuffled = train_paths.copy()
        random.Random(seed + label).shuffle(shuffled)
        cutoff = round(len(shuffled) * train_ratio)
        training = set(shuffled[:cutoff])
        for path in train_paths:
            records.append(
                ImageRecord(
                    path=path.relative_to(base).as_posix(),
                    split="train" if path in training else "val",
                    label=label,
                    class_name=class_name,
                )
            )
        for path in image_paths(base / "test" / class_name):
            records.append(
                ImageRecord(
                    path=path.relative_to(base).as_posix(),
                    split="test",
                    label=label,
                    class_name=class_name,
                )
            )
    return records


def assert_no_cluster_leakage(records: list[ImageRecord]) -> None:
    cluster_splits: dict[str, set[str]] = defaultdict(set)
    for record in records:
        if record.cluster:
            cluster_splits[record.cluster].add(record.split)
    leaking = {cluster: splits for cluster, splits in cluster_splits.items() if len(splits) > 1}
    if leaking:
        examples = list(leaking.items())[:5]
        raise AssertionError(f"pHash clusters cross splits: {examples}")
