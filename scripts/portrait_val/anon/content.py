"""Keep exact copies and pHash neighbours from crossing the internal split."""

from hashlib import sha256
from pathlib import Path

import numpy as np

from facial_recog.preprocessing.splits import perceptual_hash, phash_clusters

DISTANCE = 4


def fingerprint(path: Path, canvas):
    return sha256(canvas.tobytes()).hexdigest(), f"{perceptual_hash(path):016x}"


def distinct(files, canvases, phashes):
    """Keep the first item of each cluster in the seeded permutation.

    No subject labels exist for this manifest. Conservatively apply the same
    single-link Hamming rule to the entire eligible population. Compute clusters
    before class enrichment, including possible bridges through unselected rows.
    """
    if len(files) == 0 or len(files) != len(canvases) or len(files) != len(phashes):
        raise ValueError("Incomplete content fingerprints")
    for column, length in ((files, 64), (canvases, 64), (phashes, 16)):
        if any(len(v) != length or set(v) - set("0123456789abcdef") for v in column):
            raise ValueError("Invalid content fingerprint")
    hashes = [int(v, 16) for v in phashes]
    clusters = phash_clusters(hashes, threshold=DISTANCE)
    keep = []
    seen = set()
    for i, fields in enumerate(zip(files, canvases, clusters, strict=True)):
        keys = set(enumerate(fields))
        if seen.isdisjoint(keys):
            keep.append(i)
        seen.update(keys)
    return np.asarray(keep, np.int64), np.asarray(clusters, np.int64)


def verify(plan):
    """Also check the selected keys before sealing and at training time."""
    if plan.get("phash_distance") != DISTANCE:
        raise ValueError("Unverified content protocol")
    items = plan["items"]
    chosen, _ = distinct(
        [r["signature"][:64] for r in items],
        [r["canvas"] for r in items],
        [r["phash"] for r in items],
    )
    if len(chosen) != len(items) or len({r["cluster"] for r in items}) != len(items):
        raise ValueError("Repeated training or validation image")


def verify_canvases(batch, rows):
    if batch.shape != (len(rows), 256, 256, 3) or batch.dtype != np.uint8:
        raise ValueError("Wrong training RGB batch")
    for rgb, row in zip(batch, rows, strict=True):
        if sha256(rgb.tobytes()).hexdigest() != row["canvas"]:
            raise ValueError("Cached image is not the selected canvas")
