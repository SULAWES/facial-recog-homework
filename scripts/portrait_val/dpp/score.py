"""Offline-only D++ assessment. All recipes and pixels must have been sealed first."""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from facial_recog.preprocessing.face_geometry import MediaPipeFaceLandmarker

from .. import direct384 as direct
from .. import score_direct384 as past
from ..anon import contract as c
from ..anon import holdout
from ..evaluate import HISTORY, TAU, arm, predictions
from ..protocol import check, digest, read, write
from ..subset384 import DETECTOR
from . import diagnose, generate, report, sources


def reference(full, rows, run):
    """Retain each historical split's exact reference embedding, threshold and weight."""
    original = holdout.reference(full, rows)
    old = diagnose.history(run)
    prev = c.local(c.BASE / run / "evaluation")
    cols = old["columns"].tolist()
    j = cols.index("Dplus")
    seals = read(prev / "completion.json")["sha256"]
    for f in ("results.json", "Dplus/redetection.json"):
        check(prev / f, seals[f])
    np.testing.assert_array_equal(old["labels"], original["labels"])
    np.testing.assert_array_equal(old["original_classes"], original["probabilities"].argmax(-1))
    np.testing.assert_array_equal(old["original_au"], original["au"])
    np.testing.assert_array_equal(old["paths"], [t["input"] for t in rows])
    np.testing.assert_array_equal(old["png_sha256"][:, j], [t["Dplus"]["sha256"] for t in rows])
    np.testing.assert_allclose(old["original_features"], original["features"], rtol=0, atol=1e-4)
    original["features"] = old["original_features"]
    if float(old["threshold"]) != TAU:
        raise ValueError("Historical threshold changed")
    base = {k: old[k] for k in (*report.CONSTANTS, *report.FIXED)}
    base["columns"] = np.array(["Dplus"])
    base.update({k: old[k][:, j : j + 1] for k in report.OUT})
    base["full_index"] = np.array([r["full_index"] for r in rows])
    det = read(prev / "Dplus/redetection.json")
    return original, base, det, read(prev / "results.json")


def frozen(runs, prior, all_rows):
    """Bind the complete union of methods before loading the first evaluator."""
    rows = all_rows[384:] if prior else all_rows[:384]
    items = [{k: r[k] for k in generate.FIELDS} for r in rows]
    arms, parents = [], {}
    for run in runs:
        plan, entries = generate.reopen(run, all_rows)
        if bool(prior) != bool(plan["prior"]):
            raise ValueError("Wrong evaluation split")
        if prior:
            parents[plan["prior_run"]] = plan["prior"]
        for key in plan["arms"]:
            if key in arms or key == "Dplus":
                raise ValueError("Duplicate endpoint")
            arms.append(key)
            for row, entry in zip(items, entries, strict=True):
                if any(row[k] != entry[k] for k in generate.FIELDS):
                    raise ValueError("Input pairing drift")
                row[key] = entry[key]
    if not arms or len(arms) > 8:
        raise ValueError("Invalid arm count for frozen scorer")
    parent = None
    if prior:
        root = c.local(c.BASE / prior)
        parent = digest(root / "evaluation/completion.json")
        lock = read(root / "frozen.json")
        check(root / "frozen.json", read(root / "evaluation/completion.json")["frozen"])
        if parents != lock["runs"] or arms != lock["arms"] or lock["prior"]:
            raise ValueError("Incorrect dev comparison")
    lock = dict(
        runs={k: digest(c.BASE / k / "frozen.json") for k in runs},
        arms=arms, n=len(rows), prior=prior, prior_sha256=parent,
        history=sources.ARCHIVES, threshold=TAU,
    )
    return lock, rows, items


def assess(dest, items, arms, original, records, gallery):
    views = [
        dict(
            input=t["input"], box=t["box"], five=t["five"],
            candidates=[t[k] for k in arms], choices={k: dict(slot=j) for j, k in enumerate(arms)},
        ) for t in items
    ]
    print("Measuring sealed PNGs only", len(views), arms)
    data, model, head = predictions(
        views, original, candidates=Path("."), history=direct.ARCHIVE / HISTORY
    )
    np.testing.assert_array_equal(head, gallery)
    data["top5_hit"] = np.stack([
        past.top_five(data["features"][:, j], original["labels"], head)
        for j in range(len(arms))
    ], axis=1)
    data["png_sha256"] = np.array([[t[k]["sha256"] for k in arms] for t in items])
    detections = []
    with MediaPipeFaceLandmarker(DETECTOR) as detector:
        for key in arms:
            info, _ = arm(
                key, views, records, data, original, model, head, detector,
                candidates=Path("."), output=dest,
            )
            det = info["redetection"]
            detections.append(det)
            write(dest / key / "redetection.json", det)
            print("Redetected", key, det["detected"], det["attempted"])
    return data, detections


def assemble(base, new, arms):
    output = dict(base, columns=np.array(["Dplus", *arms]))
    for k in report.OUT:
        if base[k].shape[0] != new[k].shape[0] or new[k].shape[1] != len(arms):
            raise ValueError("Methods do not cover identical rows")
        output[k] = np.concatenate((base[k], new[k]), axis=1)
    return output


def cost(items, arms):
    latency = {}
    for k in arms:
        ms = np.asarray([t[k]["seconds"] for t in items]) * 1000
        latency[k] = dict(
            mean_ms=float(ms.mean()), p50_ms=float(np.median(ms)),
            p95_ms=float(np.percentile(ms, 95)),
            peak_mib=max(t[k]["peak_bytes"] for t in items) / 2**20,
        )
    return latency


@torch.inference_mode()
def main(name, runs, prior):
    tick = time.perf_counter()
    root = c.local(c.BASE / name)
    dest = c.local(root / "evaluation")
    full, all_rows = sources.rows()
    lock, rows, items = frozen(runs, prior, all_rows)
    root.mkdir(exist_ok=False)
    write(root / "frozen.json", lock)
    sha = digest(root / "frozen.json")
    print("Evaluation panel locked", sha, lock)
    dest.mkdir(exist_ok=False)
    source = "val_clean" if prior else "dp_clean"
    orig, data, det, ref = reference(full, rows, source)
    arms = lock["arms"]
    records = [full[t["full_index"]] for t in rows]
    new, detections = assess(dest, items, arms, orig, records, data["gallery"])
    data = assemble(data, new, arms)
    (dest / "Dplus").mkdir(exist_ok=False)
    write(dest / "Dplus/redetection.json", det)
    detections.insert(0, det)
    with (dest / "predictions.npz").open("xb") as f:
        np.savez_compressed(f, **data)
    cohort = "Val complement (uniform)" if prior else "Val development (design weights)"
    summary = report.summarize(data, detections, ref, cohort)
    summary["timing"] = cost(items, arms)
    report.tables(dest, summary)
    if prior:
        dev = report.verified(prior)
        check(c.BASE / prior / "evaluation/completion.json", lock["prior_sha256"])
        merged, dets, panel = report.merge(dev, (data, detections), full)
        old = c.BASE / "val_clean/evaluation"
        check(old / "census.json", read(old / "completion.json")["sha256"]["census.json"])
        census = report.summarize(
            merged, dets, read(old / "census.json"),
            "Val census (uniform, includes previously revealed development images)", panel,
        )
        report.tables(dest / "census", census)
    check(root / "frozen.json", sha)
    for k, frozen_sha in lock["runs"].items():
        check(c.BASE / k / "frozen.json", frozen_sha)
    write(dest / "completion.json", dict(
        frozen=sha, elapsed_seconds=time.perf_counter() - tick,
        code=digest(__file__), statistics=digest(report.__file__), history=source,
        evaluator=digest(Path(holdout.__file__).parents[1] / "evaluate.py"),
        reference=holdout.REFERENCE_SEAL, features=holdout.FEATURES, expression=past.M3_LOCK,
        sha256={
            str(p.relative_to(dest)): digest(p)
            for p in dest.rglob("*") if not p.is_symlink() and p.is_file()
        },
    ))
    print("Verified completed evaluation", name, digest(dest / "completion.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", type=c.name)
    ap.add_argument("runs", type=c.name, nargs="+")
    ap.add_argument("--prior", type=c.name)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    main(args.name, args.runs, args.prior)
