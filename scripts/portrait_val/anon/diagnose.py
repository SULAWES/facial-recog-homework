"""Secondary analyses after every participating run is independently evaluated.

No output from here is an input to the compositor, adapter or selector.
"""

import argparse
import csv

import numpy as np
from PIL import Image
from scipy.stats import spearmanr

from ..motion_metrics import Paired, estimate
from ..protocol import check, digest, read, write
from . import contract as c
from . import evidence


def area(item):
    mask = item["mask"]
    check(mask["png"], mask["sha256"])
    with Image.open(mask["png"]) as im:
        return int(np.count_nonzero(np.array(im)))


def coverage(gain, old, new, threshold, boot):
    if len(gain) != 384:
        raise ValueError("Expected paired 384 rows")
    changes = (new >= threshold).astype(float) - (old >= threshold).astype(float)
    bins = []
    samples = []
    for ix in np.argsort(gain, kind="stable").reshape(4, 96):
        group = np.isin(np.arange(len(gain)), ix)
        sample = boot.ratio(changes, group)
        samples.append(sample)
        bins.append(
            dict(
                mean_pixels=float(gain[ix].mean()),
                tar=estimate(sample),
                cosine=estimate(boot.ratio(new - old, group)),
            )
        )
    return dict(
        mean_pixels=float(gain.mean()),
        nonpositive=int((gain <= 0).sum()),
        rho=float(spearmanr(gain, new - old).statistic),
        quartiles=bins,
        largest_minus_smallest=estimate(samples[-1] - samples[0]),
    )


def conditional(before, after, split, boot):
    """Paired changes within a binary descriptive partition and their interaction."""
    if split.dtype != bool or not split.any() or split.all():
        raise ValueError("Expected two nonempty groups")
    groups = {}
    delta = []
    for name, mask in (("yes", split), ("no", ~split)):
        x, y = boot.ratio(before, mask), boot.ratio(after, mask)
        delta.append(y - x)
        groups[name] = dict(
            n=int(mask.sum()),
            weight=float(boot.w[mask].sum()),
            before=estimate(x),
            after=estimate(y),
            difference=estimate(y - x),
        )
    groups["interaction"] = estimate(delta[0] - delta[1])
    return groups


def teacher_source(run):
    base = c.BASE / run
    lock = read(base / "supervision.json")["aux"][run]
    folder = base / "aux_fixed"
    check(folder / "complete.json", lock)
    record = read(folder / "complete.json")
    check(base / "frozen.json", record["archive"])
    check(folder / "signals.npz", record["sha256"])
    with np.load(folder / "signals.npz") as z:
        return z["vit"][:, 0]


def row_table(file, d, report, pairs):
    y = d["original_classes"][:, 0]
    names = report["classes"]
    with file.open("x") as stream:
        rows = csv.writer(stream)
        rows.writerow(
            [
                "pair",
                "index",
                "source_class",
                "before",
                "after",
                "change",
                "before_fixed_match",
                "after_fixed_match",
            ]
        )
        for left, right in pairs:
            i, j = [report["columns"].index(k) for k in (left, right)]
            label = right + "-" + left
            p, q = d["pred_cls"][:, i, 0], d["pred_cls"][:, j, 0]
            signals = d["cosine"][:, [i, j]] >= report["threshold"]
            changes = (q == y).astype(int) - (p == y).astype(int)
            counts = report["transitions"][label]["all"]
            if (sum(changes == 1), sum(changes == -1)) != (counts["rescued"], counts["lost"]):
                raise ValueError("Change count mismatch")
            for pos, cls in enumerate(y):
                rows.writerow(
                    [
                        label,
                        pos,
                        names[cls],
                        names[p[pos]],
                        names[q[pos]],
                        int(changes[pos]),
                        int(signals[pos, 0]),
                        int(signals[pos, 1]),
                    ]
                )


def analyze(runs):
    _, series, d, reports, locks = evidence.read_seals(runs)
    report = reports[runs[-1]]
    keys = report["columns"]
    boot = Paired(d["labels"], d["weights"])
    y = d["original_classes"][:, 0]
    teacher = teacher_source(runs[1])
    same = y == teacher
    threshold = report["threshold"]
    match = {key: d["cosine"][:, i] >= threshold for i, key in enumerate(keys)}
    correct = {key: d["pred_cls"][:, i, 0] == y for i, key in enumerate(keys)}
    gain = np.array(
        [
            area(after) - area(before)
            for before, after in zip(series["B"], series["B1"], strict=True)
        ]
    )
    checks = coverage(
        gain, d["cosine"][:, keys.index("B")], d["cosine"][:, keys.index("B1")], threshold, boot
    )
    within = np.array([t["choice"]["within_reference"] for t in series["Dplus"]])
    pairs = [
        ("B", "B1"),
        ("B1", "B2"),
        ("D0", "D"),
        ("D", "Dfit"),
        ("Dfit", "Dplus"),
        ("D", "Dplus"),
    ]
    dest = c.local(c.BASE / runs[-1] / "secondary")
    dest.mkdir(exist_ok=False)
    table = dest / "changes.csv"
    row_table(table, d, report, pairs)
    result = dict(
        verified=locks,
        code=digest(__file__),
        transitions=digest(table),
        coverage=checks,
        auxiliary_agreement=estimate(boot.ratio(same)),
        teacher_groups={
            b + "-" + a: conditional(correct[a], correct[b], same, boot)
            for a, b in (("D0", "D"), ("Dfit", "Dplus"))
        },
        reference_groups=conditional(match["Dfit"], match["Dplus"], within, boot),
        source_class_contribution={
            b + "-" + a: (
                np.diag(
                    np.asarray(report["scratch_matrix"][b])
                    - np.asarray(report["scratch_matrix"][a])
                )
                / boot.w.sum()
            ).tolist()
            for a, b in pairs
        },
    )
    write(dest / "secondary.json", result)
    print("Post-seal diagnostics", digest(dest / "secondary.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=c.name, nargs=3, metavar="RUN")
    analyze(parser.parse_args().runs)
