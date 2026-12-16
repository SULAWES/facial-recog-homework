"""Post-score simultaneous bands for the 16 deployable D++ arms, with shared identity draws."""

import argparse
import csv

import numpy as np

from ..anon import contract as c
from ..motion_metrics import Paired, estimate
from ..protocol import check, digest, write
from . import rank, report, surface

METRICS = ("tar", "scratch", "joint")
ARMS = (
    "Legacy", "Balanced", "Expression", "Private", "Refined", "Fast", "Scout", "ScoutEye",
    "ScoutOld", "Cascade", "Union", "FixedLegacy", "FixedBalanced", "FixedExpression",
    "FixedPrivate", "Draw16",
)


def outcomes(data, j):
    """The original fixed-five-point decision and the original main expression decision."""
    if float(data["threshold"]) != report.TAU:
        raise ValueError("Different verification threshold")
    passed = data["cosine"][:, j] >= report.TAU
    retained = data["pred_cls"][:, j, 0] == data["original_classes"][:, 0]
    joint = retained & ~passed & ~data["top1_hit"][:, j]
    return np.column_stack((passed, retained, joint))


def collect():
    # Paired controls must share scores and pixels. Do not persist any underlying event vectors.
    matrices, seals, stamps, keys = {}, {}, {}, {}
    for tag, runs in (*surface.PANELS, *surface.FOLLOWUP):
        pieces = []
        for run, n in zip(runs, (384, 2220), strict=True):
            seals[run] = digest(c.BASE / run / "evaluation/completion.json")
            panel, _ = report.verified(run)
            if len(panel["full_index"]) != n:
                raise ValueError("Incomplete coverage")
            pieces.append(panel)
        left, right = pieces
        np.testing.assert_array_equal(left["columns"], right["columns"])
        for field in ("paths", "labels", "full_index", "original_classes"):
            values = np.concatenate([p[field] for p in pieces])
            np.testing.assert_array_equal(keys.setdefault(field, values), values)
        for j, arm in enumerate(left["columns"].tolist()):
            if tag == "dpp_fixed" and arm in rank.STANDARD:
                arm = "Fixed" + arm
            event = np.concatenate([outcomes(p, j) for p in pieces])
            hashes = np.concatenate([p["png_sha256"][:, j] for p in pieces])
            np.testing.assert_array_equal(stamps.setdefault(arm, hashes), hashes)
            np.testing.assert_array_equal(matrices.setdefault(arm, event), event)
    np.testing.assert_array_equal(np.sort(keys["full_index"]), np.arange(2604))
    if set(matrices) != {"Dplus", "Same", "FixedSame", *ARMS}:
        raise ValueError("Unexpected full panel")
    if len(np.unique(keys["labels"])) != 105:
        raise ValueError("Unexpected identity count")
    return matrices, keys["labels"], seals


def comparisons(events, labels, arms=ARMS):
    """Percentile intervals and centered max-absolute-deviation bands in common rate units."""
    if not arms or len(set(arms)) != len(arms) or {"Same", "FixedSame", "Dplus"}.intersection(arms):
        raise ValueError("Only independently runnable arms are eligible")
    boot = Paired(labels, np.ones(len(labels)))
    for key in ("Dplus", *arms):
        if events[key].shape != (len(labels), len(METRICS)) or events[key].dtype != bool:
            raise ValueError("Expected complete binary event columns")
    values = np.stack([events[k] for k in arms]).astype(int) - events["Dplus"]
    # Use the very same draws in all 48 contrasts. Axis order is arm, metric, replicate.
    draws = np.array([[boot.ratio(x) for x in v.T] for v in values])
    abs_deviation = np.abs(draws[:, :, 1:] - draws[:, :, :1])
    within = np.quantile(abs_deviation.max(axis=0), 0.95, axis=1)
    across = float(np.quantile(abs_deviation.max(axis=(0, 1)), 0.95))
    for i, name in enumerate(arms):
        for j, key in enumerate(METRICS):
            d = estimate(draws[i, j])
            if d["valid_draws"] != len(boot.draw):
                raise ValueError("Invalid clustered resample")
            z = d["mean"]
            net = np.bincount(boot.idx, weights=values[i, :, j], minlength=boot.n)
            yield [
                name, key, int(net.sum()), z, *d["ci95"], z - within[j], z + within[j],
                z - across, z + across, (net > 0).sum(), (net == 0).sum(), (net < 0).sum(),
            ]


def run(name):
    folder = c.local(c.BASE / name / "evaluation")
    folder.parent.mkdir(exist_ok=False)
    folder.mkdir()
    events, labels, seals = collect()
    rows = list(comparisons(events, labels))
    for key, signature in seals.items():
        check(c.BASE / key / "evaluation/completion.json", signature)
    target = folder / "bands.csv"
    with target.open("x") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "arm", "metric", "net", "delta", "lo", "hi", "family_lo", "family_hi",
            "all_lo", "all_hi", "positive", "equal", "negative",
        ])
        writer.writerows(rows)
    write(folder / "complete.json", dict(
        n=len(labels), subjects=len(np.unique(labels)), arms=list(ARMS), contrasts=len(rows),
        code=digest(__file__), scores=seals, sha256=digest(target),
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", type=c.name)
    run(parser.parse_args().name)
