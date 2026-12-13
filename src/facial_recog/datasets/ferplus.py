"""Frozen FER+ v1 data contract. Only the root annotations have original CSV row order."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from facial_recog.core.config import load_runtime_config

CLASSES = (
    "angry", "disgust", "fear", "happy", "neutral", "sad", "surprise", "contempt", "unknown",
)
VOTE_COLUMNS = (
    "anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise",
    "contempt", "unknown",
)
SPLITS = ("train", "val", "test")
CONFIG = Path("configs/fer/m3_plus_v1.yaml")
REPORTS = Path("outputs/reports/fer/m3_plus_v1")
CHECKPOINTS = Path("checkpoints/fer/m3_plus_v1")
AUDIT = REPORTS / "audit"
SAMPLES = AUDIT / "samples.csv"
FER2013 = Path("data/raw/ferplus/fer2013-kaggle.csv")
FERPLUS = Path("data/raw/ferplus/fer2013new.csv")
SOURCE_SHA256 = {
    "fer2013": "3b8d9617d1017f34733c8f2474d7784c563ce86c40a86ac12c2d37cc968f871b",
    "ferplus": "9206e20d62f56475939f516847d61753e4860caeac9718b560129541b776fc2c",
    "manifest": "a27d952a56ae7c0d984a0bbe0a5f25c715d148356e23158f5f9cc3a34c34d0a6",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fer_data() -> dict:
    data = load_runtime_config("configs/data.yaml", "data")["fer2013"]
    if tuple(data["classes"]) != CLASSES[:7]:
        raise ValueError("FER-2013 hard label order changed")
    return data


def distributions(votes: np.ndarray) -> np.ndarray:
    """One probability vector per annotator panel, independent of the remaining vote total."""
    votes = np.asarray(votes)
    if (
        votes.ndim != 2 or votes.shape[1] != len(CLASSES) or not len(votes)
        or votes.dtype.kind not in "iu" or np.any(votes < 0) or np.any(votes.sum(1) <= 0)
    ):
        raise ValueError("Expected non-negative nine-way vote counts with a positive row sum")
    return votes / votes.sum(1, keepdims=True)


def load_samples(split: str) -> tuple[list[dict], np.ndarray]:
    """Read only the requested partition after verifying the completed audit and inputs."""
    if split not in SPLITS:
        raise ValueError(f"Invalid FER+ split {split}")
    audit = json.loads((AUDIT / "audit.json").read_text())
    data = fer_data()
    if (
        audit["status"] != "passed" or audit["sources"] != SOURCE_SHA256
        or tuple(audit["classes"]) != CLASSES
        or sha256(Path(data["manifest"])) != SOURCE_SHA256["manifest"]
        or sha256(SAMPLES) != audit["samples_sha256"]
    ):
        raise ValueError("Incomplete or stale FER+ audit")
    with SAMPLES.open(newline="", encoding="utf-8") as stream:
        rows = [r for r in csv.DictReader(stream) if r["split"] == split]
    if len(rows) != audit["actual"][split]["samples"] or not rows:
        raise ValueError(f"Invalid {split} count")
    for row in rows:
        if (
            int(row["nf"]) not in (0, 1)
            or sha256(Path(data["root"]) / row["path"]) != row["jpeg_sha256"]
        ):
            raise ValueError(f"Invalid FER+ example: {row['path']}")
    votes = np.array([[int(r[f"votes_{name}"]) for name in CLASSES] for r in rows])
    return rows, distributions(votes)
