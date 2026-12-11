"""Identity-paired macro-ECR contrasts and independently scored cGAN AU checks."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from facial_recog.evaluation.external_metrics import cluster_interval
from facial_recog.evaluation.external_models import AUS, digest


def macro_draws(original, anonymous, group, multiplicities):
    """Keep the original supported classes fixed, omit draws missing an entire class."""
    pred = original.argmax(1)
    matches = pred == anonymous.argmax(1)
    strata = 7 * group + pred
    size = multiplicities.shape[1] * 7
    counts = np.bincount(strata, minlength=size).reshape(-1, 7)
    hit = np.bincount(strata, weights=matches, minlength=size).reshape(-1, 7)
    support = counts.sum(0) > 0
    den = multiplicities @ counts[:, support]
    num = multiplicities @ hit[:, support]
    res = np.full(len(den), np.nan)
    valid = np.all(den > 0, axis=1)
    res[valid] = (num[valid] / den[valid]).mean(1)
    return res


def interval(draws):
    valid = draws[np.isfinite(draws)]
    return dict(
        valid_draws=len(valid),
        ci95=np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) else None,
    )


def audit(root):
    summary = json.loads((root / "summary/results.json").read_text())
    historical = Path("outputs/reports/val/cgan_paired")
    teacher_meta = json.loads((historical / "pins_au_comparison.json").read_text())
    archive = historical / "paired_predictions.npz"
    if digest(archive) != teacher_meta["arrays_sha256"] or teacher_meta["split"] != "val":
        raise ValueError("LibreFace archive differs from its historical Val audit")
    shared = [AUS.index(f"AU{int(i):02d}") for i in teacher_meta["au_order"]]
    with np.load(root / "predictions/pins_val.npz") as f:
        orig = dict(f)
    with np.load(archive) as f:
        np.testing.assert_array_equal(f["paths"], orig["paths"])
        teacher = {k: f[k] for k in f if k.endswith("_error")}
    ids = orig["labels"]
    _, groups = np.unique(ids, return_inverse=True)
    n = int(groups.max() + 1)
    draws = np.random.default_rng(42).integers(n, size=(5000, n))
    weights = np.zeros((len(draws), n))
    np.add.at(weights, (np.arange(len(draws))[:, None], draws), 1)
    macro, comparisons, au = {}, {}, {}
    for run, details in summary["runs"].items():
        file = root / "predictions" / (run + ".npz")
        if digest(file) != details["sha256"]:
            raise ValueError(f"Changed shard {run}")
        with np.load(file) as f:
            macro[run] = {}
            for name in details["utility"]:
                macro[run][name] = macro_draws(
                    orig[name + "_fer"], f[name + "_fer"], groups, weights
                )
            if run.startswith(("v6_best__", "structure_rgb_best__")):
                changes = np.abs(f["pyfeat_au"] - orig["pyfeat_au"])
                teacher_error = teacher[run.replace("__", "_") + "_error"]
                au[run] = dict(
                    pyfeat_20=changes.mean(1),
                    pyfeat_common=changes[:, shared].mean(1),
                    libreface=teacher_error.mean(1),
                )
    for suffix in ("cgan_alpha0", "cgan_alpha0p5", "cgan_alpha1"):
        a, b = [au[p + "__" + suffix] for p in ("v6_best", "structure_rgb_best")]
        comparison = {}
        for kind in a:
            delta = b[kind] - a[kind]
            comparison[kind] = dict(
                v6=float(a[kind].mean()),
                structure=float(b[kind].mean()),
                delta=float(delta.mean()),
                ci95=cluster_interval(delta, ids),
            )
        comparisons[suffix] = comparison
    diffs = []
    for a, b in combinations(macro, 2):
        for name in macro[a]:
            diffs.append(dict(a=a, b=b, model=name, **interval(macro[b][name] - macro[a][name])))
    return dict(
        lock=summary["lock"],
        libre_sha256=teacher_meta["arrays_sha256"],
        au_order=teacher_meta["au_order"],
        au_paired=comparisons,
        macro_intervals={k: {n: interval(v) for n, v in row.items()} for k, row in macro.items()},
        macro_contrasts=diffs,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    root = parser.parse_args().report
    result = audit(root)
    from run import save

    save(root / "paired_audit.json", result)
