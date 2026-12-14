"""Independently recount all D+ Val images and quantify joint goal sensitivity.

Read only the two sealed evaluation directories and original split. Concatenate
by path instead of using the generator's full-index merge. Keep the historical
weights for the 384-row estimate only.
"""

import argparse

import numpy as np

from .. import direct384 as direct
from ..motion_metrics import Paired
from ..protocol import check, digest, read, write
from . import contract as c
from . import recount, validation


def goals(metrics):
    """Count jointly attained targets per draw, never round inputs."""
    valid = np.isfinite(np.stack(list(metrics.values()))).all(0)
    met = np.stack(
        [
            metrics["top1"] < 0.10,
            metrics["tar"] < 0.18,
            metrics["scratch"] >= 0.60,
            metrics["scratch_macro"] >= 0.40,
            metrics["nonneutral"] >= 0.60,
            metrics["mean_ecr"] >= 0.62,
            metrics["detected"] >= 0.99,
        ]
    ).sum(0)
    if not valid[0]:
        raise ValueError("Original endpoint unavailable")
    draws = met[1:][valid[1:]]
    return dict(
        point=int(met[0]),
        valid=len(draws),
        histogram=np.bincount(draws, minlength=8).tolist(),
    )


def sensitivity(data, det, report):
    boot = Paired(data["labels"], data["weights"])
    original = data["original_classes"][:, 0]
    main = data["pred_cls"][:, 0, 0] == original
    detected = np.zeros(len(original), bool)
    detected[det["indices"]] = True
    classes = report["classes"]
    values = dict(
        top1=boot.ratio(data["top1_hit"][:, 0]),
        tar=boot.ratio(data["cosine"][:, 0] >= report["threshold"]),
        scratch=boot.ratio(main),
        scratch_macro=np.mean([boot.ratio(main, original == i) for i in range(len(classes))], 0),
        nonneutral=boot.ratio(main, original != classes.index("neutral")),
        mean_ecr=boot.ratio((data["pred_cls"][:, 0] == data["original_classes"]).mean(1)),
        detected=boot.ratio(detected),
    )
    for k, x in values.items():
        recorded = report["metrics"][k]["Dplus"]
        np.testing.assert_allclose(x[0], recorded["mean"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(
            np.nanpercentile(x[1:], [2.5, 97.5]), recorded["ci95"], atol=1e-12, rtol=0
        )
    return goals(values)


def panel(root):
    report, stamp = validation.verified(root)
    folder = root / "evaluation"
    with np.load(folder / "predictions.npz") as f:
        np.testing.assert_array_equal(f["columns"], report["columns"])
        np.testing.assert_array_equal(f["models"], report["models"])
        j = report["columns"].index("Dplus")
        shared = (
            "paths",
            "labels",
            "weights",
            "original_features",
            "original_classes",
            "original_au",
        )
        cols = ("features", "cosine", "top1_hit", "top5_hit", "pred_cls", "au", *report["models"])
        data = {k: f[k] for k in (*shared, "threshold", "gallery")}
        data.update({k: f[k][:, j : j + 1] for k in cols})
    det = read(folder / "Dplus/redetection.json")
    return data, det, report, stamp


def union(a, b, detections):
    values = {}
    if set(a) != set(b):
        raise ValueError("Inconsistent archives")
    for k in a:
        if k in ("gallery", "threshold"):
            np.testing.assert_array_equal(a[k], b[k])
            values[k] = a[k]
        else:
            values[k] = np.concatenate((a[k], b[k]))
    paths = values["paths"]
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate image")
    values["weights"] = np.ones(len(paths))
    first, extra = detections
    indices = list(first["indices"]) + [i + len(a["paths"]) for i in extra["indices"]]
    det = dict(
        attempted=len(paths),
        indices=indices,
        cosine=list(first["cosine"]) + list(extra["cosine"]),
        detected=first["detected"] + extra["detected"],
    )
    return values, det


def main(run, prior):
    base = c.local(c.BASE / run)
    parent = c.local(c.BASE / prior)
    a, da, dev, _ = panel(parent)
    b, db, extra, seal = panel(base)
    check(parent / "evaluation/completion.json", seal["prior"])
    full = read(base / "evaluation/census.json")
    merged, detection = union(a, b, (da, db))
    records, subset, _ = direct.inputs()
    np.testing.assert_array_equal(a["paths"], [records[i].path for i in subset])
    expected = {r.path: r.label for r in records}
    actual = dict(zip(merged["paths"], merged["labels"], strict=True))
    if expected != actual or full["columns"] != ["Dplus"]:
        raise ValueError("Different Val population")
    result = dict(
        official=digest(base / "evaluation/completion.json"),
        code=digest(__file__),
        audit=recount.verify(merged, [detection], full),
        development=sensitivity(a, da, dev),
        complement=sensitivity(b, db, extra),
        census=sensitivity(merged, detection, full),
    )
    write(base / "census_check.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=c.name)
    parser.add_argument("--prior", type=c.name, required=True)
    args = parser.parse_args()
    main(args.run, args.prior)
