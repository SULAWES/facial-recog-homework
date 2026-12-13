"""Audit original FER row order and exact JPEG equivalents before M3+ training."""

from __future__ import annotations

import csv
import hashlib
import io
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from facial_recog.core.utils import write_json
from facial_recog.datasets.ferplus import (
    AUDIT,
    CLASSES,
    FER2013,
    FERPLUS,
    SAMPLES,
    SOURCE_SHA256,
    SPLITS,
    VOTE_COLUMNS,
    distributions,
    fer_data,
    sha256,
)
from facial_recog.datasets.manifest import ImageRecord, read_manifest

ORIGINAL_ORDER = ("angry", "disgust", "fear", "happy", "sad", "surprise", "neutral")
HEADER = [
    "Usage", "Image name", "neutral", "happiness", "surprise", "sadness", "anger",
    "disgust", "fear", "contempt", "unknown", "NF",
]
EXPECTED = {"Training": 28554, "PublicTest": 3578, "PrivateTest": 3573}
Key = tuple[str, str, str]  # SHA-256 of JPEG, Usage and original hard class


@dataclass(frozen=True)
class Panel:
    row: int
    name: str
    key: Key
    pixels: str
    votes: tuple[int, ...]
    nf: int

    def fields(self) -> dict:
        jpeg, usage, label = self.key
        return {
            "row_id": self.row, "ferplus_name": self.name, "usage": usage,
            "label": CLASSES.index(label), "class_name": label,
            "raw_sha256": self.pixels, "jpeg_sha256": jpeg, "nf": self.nf,
            **{f"votes_{c}": v for c, v in zip(CLASSES, self.votes, strict=True)},
        }


def read_panels(original: Path, labels: Path) -> list[Panel]:
    panels = []
    with original.open(newline="") as src, labels.open(newline="", encoding="utf-8-sig") as ann:
        fer, plus = csv.DictReader(src), csv.DictReader(ann)
        if fer.fieldnames != ["emotion", "pixels", "Usage"] or plus.fieldnames != HEADER:
            raise ValueError("Unexpected FER-2013 or FER+ root CSV header")
        for i, (raw, row) in enumerate(zip(fer, plus, strict=True)):
            usage = raw["Usage"]
            if usage not in EXPECTED or usage != row["Usage"] or None in raw or None in row:
                raise ValueError(f"Invalid columns or mismatched Usage at row {i}")
            label = int(raw["emotion"])
            if not 0 <= label < len(ORIGINAL_ORDER):
                raise ValueError(f"Invalid FER-2013 label at row {i}")
            pixels = bytes(map(int, raw["pixels"].split()))
            if len(pixels) != 48 * 48:
                raise ValueError(f"Invalid original image at row {i}")
            jpeg = io.BytesIO()
            Image.frombytes("L", (48, 48), pixels).save(jpeg, format="JPEG", quality=95)
            key = hashlib.sha256(jpeg.getvalue()).hexdigest(), usage, ORIGINAL_ORDER[label]
            votes = tuple(int(row[c]) for c in VOTE_COLUMNS)
            nf = int(row["NF"])
            if min(*votes, nf) < 0 or (nf <= 1 and not sum(votes)):
                raise ValueError(f"Invalid FER+ votes at row {i}")
            panels.append(Panel(
                i, row["Image name"], key, hashlib.sha256(pixels).hexdigest(), votes, nf,
            ))
    return panels


def vote_summary(panels: list[Panel]) -> dict:
    counts = np.asarray([p.votes for p in panels], dtype=int)
    result = {
        "samples": len(panels),
        "nf_histogram": dict(Counter(p.nf for p in panels)),
        "vote_totals": dict(zip(CLASSES, counts.sum(0).tolist(), strict=True)),
        "vote_histograms": {
            c: dict(Counter(counts[:, j].tolist())) for j, c in enumerate(CLASSES)
        },
        "remaining_votes": dict(Counter(counts.sum(1).tolist())),
    }
    if (counts.sum(1) > 0).all():
        y = distributions(counts)
        result.update(
            mean_distribution=dict(zip(CLASSES, y.mean(0).tolist(), strict=True)),
            tied_max=int(((counts == counts.max(1, keepdims=True)).sum(1) > 1).sum()),
            max_share_below_half=int((y.max(1) < 0.5).sum()),
            any_single_vote=int((counts == 1).any(1).sum()),
        )
    return result


def name_audit(panels: list[Panel]) -> dict:
    names = Counter(p.name for p in panels if p.name)
    offsets = Counter()
    for p in panels:
        match = re.fullmatch(r"fer(\d+)\.png", p.name)
        if match:
            offsets[int(match[1]) - p.row] += 1
    return {
        "empty": sum(not p.name for p in panels),
        "duplicate_nonempty": {k: n for k, n in names.items() if n > 1},
        "offset_from_zero_based_row": dict(offsets),
        "nonmatching_format": sum(names.values()) - sum(offsets.values()),
    }


def align(panels: list[Panel], records: list[ImageRecord], root: Path) -> tuple[dict, list, list]:
    """Require matching multisets. Never assign votes across an ambiguous Train/Val boundary."""
    by_key: dict[Key, list[ImageRecord]] = defaultdict(list)
    splits: dict[str, set[str]] = defaultdict(set)
    decoded: dict[str, str] = {}
    if len({r.path for r in records}) != len(records):
        raise ValueError("Duplicate project path")
    for r in records:
        usage = Path(r.path).stem.split("_")[0]
        if (
            usage not in EXPECTED or r.split not in SPLITS
            or (usage == "Training") != (r.split != "test")
            or not 0 <= r.label < 7 or CLASSES[r.label] != r.class_name
        ):
            raise ValueError(f"Invalid project split or label: {r.path}")
        path = root / r.path
        digest = sha256(path)
        with Image.open(path) as image:
            if image.size != (48, 48) or image.mode != "L":
                raise ValueError(f"Invalid project JPEG: {path}")
            pixels = image.tobytes()
            mirror = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT).tobytes()
        # Also protect against two different encodings or a horizontal mirror across splits.
        decoded[digest] = hashlib.sha256(min(pixels, mirror)).hexdigest()
        splits[decoded[digest]].add(r.split)
        by_key[digest, usage, r.class_name].append(r)

    groups: dict[Key, list[Panel]] = defaultdict(list)
    originals: dict[str, set[str]] = defaultdict(set)
    for p in panels:
        groups[p.key].append(p)
        originals[p.key[0]].add(p.pixels)
    collisions = [j for j, v in originals.items() if len(v) != 1]
    if collisions:
        raise ValueError("Lossy compression collapsed distinct original images")
    expected = Counter(p.key for p in panels)
    observed = Counter({k: len(v) for k, v in by_key.items()})
    if expected != observed:
        raise ValueError(
            f"JPEG/Usage/label multiset mismatch: missing={(expected - observed).total()}, "
            f"extra={(observed - expected).total()}"
        )

    ledger, samples = [], []
    used: dict[str, set[str]] = defaultdict(set)
    kept: dict[str, list[Panel]] = defaultdict(list)
    for key, group in groups.items():
        candidates = by_key[key]
        possible = {r.split for r in candidates}
        token = decoded[key[0]]
        # All members have identical original pixels, JPEG bytes, Usage and hard label.
        # Within one split, consume each copy once. No claim of original filename identity.
        for panel, copy in zip(group, candidates, strict=True):
            status = "kept"
            split = copy.split if len(possible) == 1 else ""
            if panel.nf > 1:
                status = "nf_gt_1"
            elif not split:
                status = "ambiguous_train_val"
            elif split == "test" and splits[token] != {"test"}:
                status = "test_seen_in_train_or_val"
            elif split == "val" and "train" in splits[token]:
                status = "val_seen_in_train"
            row = {
                **panel.fields(), "path": copy.path if split else "", "split": split,
                "equivalent_files": len(candidates), "pixel_group": token,
            }
            ledger.append({
                **row, "status": status,
                "candidates": "|".join(r.path for r in candidates) if len(candidates) > 1 else "",
            })
            if status == "kept":
                samples.append(row)
                used[token].add(split)
                kept[split].append(panel)

    if any(len(v) > 1 for v in used.values()) or set(kept) != set(SPLITS):
        raise ValueError("FER+ split leakage or empty split")
    order = {r.path: i for i, r in enumerate(records)}
    samples.sort(key=lambda r: order[r["path"]])
    ledger.sort(key=lambda r: r["row_id"])
    return {
        "alignment_failures": 0,
        "project_splits": dict(Counter(r.split for r in records)),
        "original_unique_pixels": len(originals),
        "jpeg_verifications": len(records),
        "jpeg_group_size_histogram": dict(Counter(Counter(p.key[0] for p in panels).values())),
        "equivalence_size_histogram": dict(Counter(expected.values())),
        "cross_split_groups_before": dict(Counter(
            "+".join(sorted(v)) for v in splits.values() if len(v) > 1
        )),
        "cross_split_groups_after": sum(len(v) > 1 for v in used.values()),
        "decisions": dict(Counter(r["status"] for r in ledger)),
        "retained_by_usage": dict(Counter(r["usage"] for r in samples)),
        "actual": {s: vote_summary(kept[s]) for s in SPLITS},
    }, ledger, samples


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    AUDIT.mkdir(parents=True, exist_ok=False)
    report = {"status": "failed", "classes": CLASSES}
    try:
        data = fer_data()
        manifest = Path(data["manifest"])
        report["sources"] = {
            "fer2013": sha256(FER2013), "ferplus": sha256(FERPLUS), "manifest": sha256(manifest),
        }
        if report["sources"] != SOURCE_SHA256:
            raise ValueError("Unexpected source CSV or project manifest SHA-256")
        panels = read_panels(FER2013, FERPLUS)
        eligible = [p for p in panels if p.nf <= 1]
        report.update(
            names=name_audit(panels),
            original=vote_summary(panels),
            nf_0_or_1=vote_summary(eligible),
            by_usage={
                u: vote_summary([p for p in eligible if p.key[1] == u]) for u in EXPECTED
            },
        )
        if len(panels) != 35887 or Counter(p.key[1] for p in eligible) != EXPECTED:
            raise ValueError("Unexpected source or NF-filtered counts")
        stats, ledger, samples = align(panels, read_manifest(manifest), Path(data["root"]))
        report.update(stats)
        write_csv(AUDIT / "alignment.csv", ledger)
        write_csv(SAMPLES, samples)
        report.update(status="passed", samples_sha256=sha256(SAMPLES))
    except Exception as exc:
        report.update(error=str(exc))
        raise
    finally:
        write_json(AUDIT / "audit.json", report)
    print(AUDIT, report["decisions"], {s: v["samples"] for s, v in report["actual"].items()})


if __name__ == "__main__":
    main()
