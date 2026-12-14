"""Frozen, offline four-way comparison. A and B use archived predictions only."""

import csv
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from facial_recog.preprocessing.face_geometry import MediaPipeFaceLandmarker

from . import direct384 as direct
from . import guided384 as guided
from . import score_direct384 as past
from .evaluate import HISTORY, TAU, arm, predictions
from .motion_metrics import Paired, estimate
from .protocol import check, digest, read, write
from .subset384 import DETECTOR

OUT = guided.REPORT / "evaluation"
DIRECT_LOCK = "95f7df77a36333815faab8f8619677eb8208382b7b2d7c1d0fac2816cc495772"
COLS = ("A", "B", *guided.ARMS)


def archived(rows, original, items, prior):
    check(past.OUT / "completion.json", DIRECT_LOCK)
    archive = read(past.OUT / "completion.json")
    check(direct.REPORT / "frozen.json", archive["frozen"])
    for name in ("predictions.npz", "A_redetection.json", "B/redetection.json", "results.json"):
        check(past.OUT / name, archive["sha256"][name])
    with np.load(past.OUT / "predictions.npz") as f:
        old = dict(f)
    for k in ("paths", "models", "original_classes", "weights", "labels", "strata", "threshold"):
        np.testing.assert_array_equal(old[k], prior[k])
    np.testing.assert_array_equal(old["columns"], COLS[:2])
    np.testing.assert_array_equal(old["paths"], [r["input"] for r in rows])
    np.testing.assert_array_equal(
        old["png_sha256"], [[t[k]["sha256"] for k in COLS[:2]] for t in items]
    )
    for k in ("features", "au"):
        np.testing.assert_array_equal(old["original_" + k], original[k])
    return old, [read(past.OUT / name) for name in ("A_redetection.json", "B/redetection.json")]


def comparisons(stats, truth, classes):
    if tuple(stats) != COLS or classes.shape != (len(truth), 4):
        raise ValueError("Expected A/B/C0/C1 in locked order")
    metrics = {}
    for k in stats["A"]:
        values = {arm: v[k] for arm, v in stats.items()}
        metrics[k] = {arm: estimate(x) for arm, x in values.items()}
        for ref in COLS[:-1]:
            metrics[k]["C1-" + ref] = estimate(values["C1"] - values[ref])
    counts = {
        COLS[j] + "-" + COLS[i]: past.changes(truth, classes[:, [i, j]])
        for i, j in combinations(range(4), 2)
    }
    return metrics, counts


def timing(items):
    result = {}
    for k in guided.ARMS:
        ms = 1000 * np.array([r[k]["seconds"] for r in items])
        result[k] = dict(
            mean_ms=float(ms.mean()),
            p50_ms=float(np.median(ms)),
            p95_ms=float(np.percentile(ms, 95)),
            peak_mib=max(r[k]["peak_bytes"] for r in items) / 2**20,
        )
    return result


@torch.inference_mode()
def main():
    start = time.perf_counter()
    seal = digest(guided.REPORT / "frozen.json")
    records, rows, direct_items, prior, _, orig = past.sealed()
    items = guided.sealed(rows)
    old, detection = archived(rows, orig, direct_items, prior)
    views = [
        dict(
            input=r["input"],
            box=r["box"],
            five=r["five"],
            candidates=[t[k] for k in guided.ARMS],
            choices={k: dict(slot=j) for j, k in enumerate(guided.ARMS)},
        )
        for r, t in zip(rows, items, strict=True)
    ]
    OUT.mkdir(exist_ok=False)
    print("Seals verified. Evaluating C0 and C1 only.", flush=True)
    out, m1, gallery = predictions(
        views, orig, candidates=Path("."), history=direct.ARCHIVE / HISTORY
    )
    np.testing.assert_array_equal(gallery, old["gallery"])
    out["top5_hit"] = np.stack(
        [past.top_five(out["features"][:, j], orig["labels"], gallery) for j in range(2)], axis=1
    )
    pred = {k: np.concatenate([old[k], v], axis=1) for k, v in out.items()}
    if (pred["top1_hit"] & ~pred["top5_hit"]).any():
        raise ValueError("Top-1 outside Top-5")
    with MediaPipeFaceLandmarker(DETECTOR) as detector:
        for key in guided.ARMS:
            result, _ = arm(
                key,
                views,
                records,
                out,
                orig,
                m1,
                gallery,
                detector,
                candidates=Path("."),
                output=OUT,
            )
            detection.append(result["redetection"])
            write(OUT / key / "redetection.json", detection[-1])
    np.savez_compressed(
        OUT / "predictions.npz",
        **{k: v for k, v in old.items() if k not in {*out, "columns", "png_sha256"}},
        **pred,
        columns=COLS,
        png_sha256=np.column_stack(
            [old["png_sha256"], [[t[k]["sha256"] for k in guided.ARMS] for t in items]]
        ),
    )
    boot = Paired(old["labels"], old["weights"])
    stats = {}
    for j, k in enumerate(COLS):
        stats[k] = past.metrics(pred, orig, j, detection[j], boot)
        stats[k]["cosine"] = boot.ratio(pred["cosine"][:, j])
    metrics, counts = comparisons(stats, old["original_classes"][:, 0], pred["pred_cls"][:, :, 0])
    history = read(past.OUT / "results.json")
    for key, entry in history["metrics"].items():
        for col in COLS[:2]:
            if metrics[key][col] != entry[col]:
                raise ValueError(f"Historical {key} drift for {col}")
    if counts["B-A"] != history["transitions"]:
        raise ValueError("Historical changes differ")
    report = dict(
        metrics=metrics,
        transitions=counts,
        timing=timing(items),
        n=len(items),
        threshold=TAU,
        identities=boot.n,
        detected=[d["detected"] for d in detection],
        evaluation_seconds=time.perf_counter() - start,
    )
    write(OUT / "results.json", report)
    with (OUT / "paired.csv").open("x") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "arm_or_delta", "mean", "lower", "upper", "valid_draws"])
        for k, entry in metrics.items():
            for name, d in entry.items():
                writer.writerow([k, name, d["mean"], *d["ci95"], d["valid_draws"]])
    check(guided.REPORT / "frozen.json", seal)
    write(
        OUT / "completion.json",
        dict(
            direct=DIRECT_LOCK,
            frozen=seal,
            code=digest(__file__),
            sha256={
                str(p.relative_to(OUT)): digest(p)
                for p in OUT.rglob("*")
                if p.is_file() and not p.is_symlink()
            },
        ),
    )
    print(
        "Completed",
        report["n"],
        report["identities"],
        report["detected"],
        report["timing"],
        flush=True,
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
