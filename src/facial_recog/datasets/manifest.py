from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ImageRecord:
    path: str
    split: str
    label: int
    class_name: str
    cluster: str = ""
    phash: str = ""


MANIFEST_FIELDS = ("path", "split", "label", "class_name", "cluster", "phash")


def write_manifest(path: str | Path, records: list[ImageRecord]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for record in records:
            writer.writerow({field: getattr(record, field) for field in MANIFEST_FIELDS})


def read_manifest(path: str | Path, split: str | None = None) -> list[ImageRecord]:
    with Path(path).open("r", newline="", encoding="utf-8") as stream:
        records = [
            ImageRecord(
                path=row["path"],
                split=row["split"],
                label=int(row["label"]),
                class_name=row["class_name"],
                cluster=row.get("cluster", ""),
                phash=row.get("phash", ""),
            )
            for row in csv.DictReader(stream)
        ]
    if split is not None:
        records = [record for record in records if record.split == split]
    return records

def selected_indices(path: Path, records: list[ImageRecord]) -> list[int]:
    """Resolve an ordered subset against its full geometry-valid manifest."""
    items = json.loads(path.read_text())["items"]
    indices = [item["full_index"] for item in items]
    if not indices or any(type(i) is not int or not 0 <= i < len(records) for i in indices):
        raise ValueError("Invalid full-manifest indices")
    if indices != sorted(set(indices)):
        raise ValueError("Selection must use unique indices in full-manifest order")
    if any(records[i].path != item["input"] for i, item in zip(indices, items, strict=True)):
        raise ValueError("Selection paths no longer match full-manifest indices")
    return indices
