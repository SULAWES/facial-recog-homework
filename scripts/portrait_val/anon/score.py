"""Offline only. Append sealed, saved PNG arms to the audited A/B/C0/C1 comparison."""

import argparse
import csv
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from facial_recog.preprocessing.face_geometry import MediaPipeFaceLandmarker

from .. import direct384 as direct
from .. import guided384 as guided
from .. import score_direct384 as past
from .. import score_guided384 as history
from ..evaluate import CLASSES, HISTORY, MODELS, TAU, arm, predictions
from ..motion_metrics import Paired, estimate
from ..protocol import check, digest, read, write
from ..subset384 import DETECTOR
from . import contract as c

HISTORY_LOCK = "e8d3bf55b449ddd0469150ddea19d0e7964305f7710d911a27e8c2d83b57b921"


def verified(folder, seal):
    check(folder / "completion.json", seal)
    record = read(folder / "completion.json")
    check(folder.parent / "frozen.json", record["frozen"])
    for k, sha in record["sha256"].items():
        check(folder / k, sha)
    with np.load(folder / "predictions.npz") as f:
        return dict(f)


def historical(rows, original, items, prior):
    ab, detection = history.archived(rows, original, items, prior)
    cg = guided.sealed(rows)
    old = verified(history.OUT, HISTORY_LOCK)
    for key in (
        "paths",
        "models",
        "original_classes",
        "weights",
        "labels",
        "strata",
        "threshold",
        "gallery",
        "original_au",
        "original_features",
    ):
        np.testing.assert_array_equal(old[key], ab[key])
    np.testing.assert_array_equal(old["columns"], history.COLS)
    np.testing.assert_array_equal(old["png_sha256"][:, :2], ab["png_sha256"])
    np.testing.assert_array_equal(
        old["png_sha256"][:, 2:], [[t[k]["sha256"] for k in guided.ARMS] for t in cg]
    )
    for k in guided.ARMS:
        detection.append(read(history.OUT / k / "redetection.json"))
    return old, detection


def append_previous(old, detection, run, rows):
    folder = c.BASE / run / "evaluation"
    plan, items = c.sealed(run, rows)
    new = verified(folder, digest(folder / "completion.json"))
    cols = list(old["columns"])
    arms = plan["arms"]
    for key, array in old.items():
        if key == "columns":
            np.testing.assert_array_equal(new[key], cols + arms)
        elif key in {
            "paths",
            "models",
            "original_classes",
            "weights",
            "labels",
            "strata",
            "threshold",
            "gallery",
            "original_au",
            "original_features",
        }:
            np.testing.assert_array_equal(new[key], array)
        else:
            np.testing.assert_array_equal(new[key][:, : len(cols)], array)
    np.testing.assert_array_equal(
        new["png_sha256"][:, len(cols) :], [[t[k]["sha256"] for k in arms] for t in items]
    )
    for k in arms:
        detection.append(read(folder / k / "redetection.json"))
    return new


def summarize(data, orig, detection):
    cols = data["columns"].tolist()
    if len(cols) != len(set(cols)) or len(detection) != len(cols):
        raise ValueError("Column mismatch")
    boot = Paired(data["labels"], data["weights"])
    if boot.n != 102 or len(data["labels"]) != 384 or abs(boot.w.sum() - 2604) > 1e-8:
        raise ValueError("Cohort changed")
    stats = {}
    truth = data["original_classes"][:, 0]
    pred = data["pred_cls"][:, :, 0]
    for j, k in enumerate(cols):
        stats[k] = past.metrics(data, orig, j, detection[j], boot)
        stats[k]["cosine"] = boot.ratio(data["cosine"][:, j])
    metrics = {}
    for key in stats["A"]:
        values = {k: v[key] for k, v in stats.items()}
        metrics[key] = {k: estimate(v) for k, v in values.items()}
        for left, right in combinations(cols, 2):
            metrics[key][f"{right}-{left}"] = estimate(values[right] - values[left])
    flips = {
        f"{cols[j]}-{cols[i]}": past.changes(truth, pred[:, [i, j]])
        for i, j in combinations(range(len(cols)), 2)
    }
    confusions = {}
    for j, k in enumerate(cols):
        counts = np.zeros((7, 7))
        np.add.at(counts, (truth, pred[:, j]), boot.w)
        confusions[k] = counts.tolist()
    return dict(
        columns=cols,
        metrics=metrics,
        transitions=flips,
        scratch_matrix=confusions,
        classes=list(CLASSES),
        models=list(MODELS),
        n=len(truth),
        threshold=TAU,
        identities=boot.n,
        detected=[d["detected"] for d in detection],
    )


def tables(folder, report):
    with (folder / "paired.csv").open("x") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "arm_or_delta", "mean", "lower", "upper", "valid_draws"])
        for k, entry in report["metrics"].items():
            for col, obj in entry.items():
                writer.writerow([k, col, obj["mean"], *obj["ci95"], obj["valid_draws"]])
    with (folder / "summary.csv").open("x") as f:
        writer = csv.writer(f)
        writer.writerow(["arm", *report["metrics"]])
        for col in report["columns"]:
            writer.writerow([col, *(v[col]["mean"] for v in report["metrics"].values())])


@torch.inference_mode()
def score(run, previous):
    started = time.perf_counter()
    root = c.BASE / run
    folder = c.local(root / "evaluation")
    seal = digest(root / "frozen.json")
    records, rows, prior_items, prior, _, orig = past.sealed()
    plan, items = c.sealed(run, rows)
    old, detection = historical(rows, orig, prior_items, prior)
    locks = {"guided": HISTORY_LOCK}
    for other in previous:
        locks[other] = digest(c.BASE / other / "evaluation/completion.json")
        old = append_previous(old, detection, other, rows)
    arms = plan["arms"]
    cols = old["columns"].tolist() + arms
    if len(set(cols)) != len(cols) or plan["split"] != "val":
        raise ValueError("Bad arm names or split")
    folder.mkdir(exist_ok=False)
    views = [
        dict(
            input=r["input"],
            box=r["box"],
            five=r["five"],
            candidates=[t[k] for k in arms],
            choices={k: dict(slot=j) for j, k in enumerate(arms)},
        )
        for r, t in zip(rows, items, strict=True)
    ]
    print("Verified archive and all PNGs. New inference only:", arms, flush=True)
    out, m1, gallery = predictions(
        views, orig, candidates=Path("."), history=direct.ARCHIVE / HISTORY
    )
    np.testing.assert_array_equal(gallery, old["gallery"])
    out["top5_hit"] = np.stack(
        [past.top_five(out["features"][:, j], orig["labels"], gallery) for j in range(len(arms))],
        axis=1,
    )
    if (out["top1_hit"] & ~out["top5_hit"]).any():
        raise ValueError("Top-1 outside Top-5")
    with MediaPipeFaceLandmarker(DETECTOR) as detector:
        for key in arms:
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
                output=folder,
            )
            detection.append(result["redetection"])
            write(folder / key / "redetection.json", detection[-1])
    out["png_sha256"] = np.asarray([[t[k]["sha256"] for k in arms] for t in items])
    data = {
        **old,
        **{k: np.concatenate([old[k], v], 1) for k, v in out.items()},
        "columns": np.array(cols),
    }
    np.savez_compressed(folder / "predictions.npz", **data)
    report = summarize(data, orig, detection)
    for key, row in read(history.OUT / "results.json")["metrics"].items():
        for col, value in row.items():
            if report["metrics"][key][col] != value:
                raise ValueError(f"Historical drift in {key} {col}")
    timing = {}
    for k in arms:
        ms = np.array([t[k]["seconds"] for t in items]) * 1000
        timing[k] = dict(
            mean_ms=ms.mean(),
            p50_ms=np.median(ms),
            p95_ms=np.percentile(ms, 95),
            peak_mib=max(t[k]["peak_bytes"] for t in items) / 2**20,
        )
    report.update(timing=timing, evaluation_seconds=time.perf_counter() - started)
    write(folder / "results.json", report)
    tables(folder, report)
    check(root / "frozen.json", seal)
    write(
        folder / "completion.json",
        dict(
            frozen=seal,
            previous=locks,
            code=digest(__file__),
            sha256={
                str(p.relative_to(folder)): digest(p)
                for p in folder.rglob("*")
                if p.is_file() and not p.is_symlink()
            },
        ),
    )
    print((folder / "summary.csv").read_text(), report["timing"], report["detected"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=c.name)
    ap.add_argument("--previous", type=c.name, nargs="*", default=[])
    args = ap.parse_args()
    torch.set_num_threads(2)
    score(args.run, args.previous)
