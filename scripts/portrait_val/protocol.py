"""Frozen, Pins-Val-only experiment contract. No evaluator imports."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.stats import rankdata

from facial_recog.core.config import load_runtime_config
from facial_recog.datasets.manifest import read_manifest, selected_indices

ROOT = Path("outputs/reports/val")
REPORT = ROOT / "portrait_val"
OUT = Path("outputs/val/anonymized/portrait_val")
BANK = Path("data/processed/geoanon_v2/proxies")
GEOM = Path("data/processed/pins/geometry")
SELECTION = ROOT / "geoanon_v1/selections"
LOCK = Path("scripts/portrait_val/assets.json")
ASSETS = Path("/root/autodl-tmp/portrait_val")
ARMS = ("self", "first", "four", "eight")
SEED = 42
PINS = load_runtime_config("configs/data.yaml", "data")["pins"]
FIXED = {
    BANK / "manifest.json": "ade293fb49064fb286bab9d988b7c1def86def4a73dfa821e4b181b7926ed1ca",
    SELECTION
    / "selection10.json": "544335b6a0021b7635b4598a5e4dad847d1f7916151d31b5b4647d01c09654a0",
    SELECTION
    / "selection50.json": "f41a3b272585d2cb803566953a0d2a0933d4c32cad52e455efeaa5ed1b453a8f",
    Path(PINS["manifest"]): "2402bc9963a0803222b0ddfb75e781302775b52bc1ae4f46b74e4b5804dbeed9",
    Path(
        "checkpoints/external/mediapipe/face_landmarker.task"
    ): "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    data = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=1)
    with path.open("x") as f:
        f.write(data + "\n")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def check(path, sha):
    if digest(path) != sha:
        raise ValueError(f"Fingerprint mismatch: {path}")


def inputs():
    for p, h in FIXED.items():
        check(p, h)
    records = [
        r
        for r in read_manifest(PINS["manifest"], "val")
        if (GEOM / Path(r.path).with_suffix(".npz")).is_file()
    ]
    ten, fifty = [selected_indices(SELECTION / f"selection{n}.json", records) for n in (10, 50)]
    if len(records) != 2604 or len(ten) != 10 or len(fifty) != 50 or not set(ten) <= set(fifty):
        raise ValueError("Fixed Pins Val cohort changed")
    return records, ten, fifty


def draw(index):
    first = int(np.random.default_rng(SEED + index).integers(64))
    rng = np.random.default_rng([SEED, index, 1])
    return [first, *rng.choice(np.delete(np.arange(64), first), 3, replace=False).tolist()]


def load_png(path, sha):
    check(path, sha)
    with Image.open(path) as f:
        if f.format != "PNG" or f.size != (256, 256) or f.mode != "RGB":
            raise ValueError("Invalid final PNG")
        return np.array(f)


def choose(rows):
    complete = [r for r in rows if r["valid"]]
    passed = [r for r in complete if r["passed"]]
    if not complete:
        return dict(slot=None, status="no_complete_candidate")
    if not passed:
        best = min(complete, key=lambda r: (r["risk"], r["slot"]))
        return dict(slot=best["slot"], status="privacy_fallback")
    scores = rankdata([r["errors"] for r in passed], axis=0, method="average") @ [5, 3, 2]
    score, slot = min(zip(scores, [r["slot"] for r in passed], strict=True))
    return dict(slot=slot, status="ok", rank_sum=score / 10)


def decide(rows):
    if [r["slot"] for r in rows] != list(range(8)):
        raise ValueError("Candidate order or coverage differs")
    return dict(
        first=dict(
            slot=0 if rows[0].get("png") else None,
            status="ok" if rows[0]["valid"] else "incomplete",
        ),
        four=choose(rows[:4]),
        eight=choose(rows),
    )


def accounting(items, key):
    results = [i["choices"][key] for i in items]
    failed = sum(r["slot"] is None for r in results)
    return dict(
        attempts=len(items),
        failed=failed,
        incomplete=sum(r["status"] in ("incomplete", "no_complete_candidate") for r in results),
        privacy_fallback=sum(r["status"] == "privacy_fallback" for r in results),
    )


def verify_row(row, index, path):
    if row["input"] != path or row["full_index"] != index or row["proxies"] != draw(index):
        raise ValueError("Source/assignment mismatch")
    for j, r in enumerate(row["candidates"]):
        proxy = draw(index)[j % 4]
        if (r["slot"], r["proxy"], r["corrected"]) != (j, proxy, j >= 4):
            raise ValueError("Candidate/parent mismatch")
        if r.get("png") and r["png"] != f"{index}/{j}.png":
            raise ValueError("Wrong candidate path")
        if not r["valid"] and not r.get("failure"):
            raise ValueError("Missing failure reason")
    if decide(row["candidates"]) != row["choices"]:
        raise ValueError("Selection replay differs")
