"""Post-seal projection vs composite checks. Only write pooled estimates, never ROI data."""

import argparse
import csv
import time

import cv2
import numpy as np
import torch

from ..anon import contract as c
from ..anon import four
from ..motion_metrics import Paired, estimate
from ..protocol import check, digest, read, write
from . import measure, mesh, movement, report, signals, sources

PANELS = (
    ("dpp", ("dpp_dev", "dpp_full")),
    ("dpp_eye", ("dpp_eye_dev", "dpp_eye_full")),
    ("dpp_route", ("dpp_route_eval", "dpp_route_full")),
)
# The first six methods already have full projection measurements. Add the other six.
EXTRA = ("Same", "Legacy", "ScoutEye", "ScoutOld", "Cascade", "Union")
REGIONS = ("EAR", "iris", "brows", "mouth")


def insert(panel, data):
    """Duplicate controls may differ in batching. Their decoded boundaries must be identical."""
    for j, name in enumerate(data["columns"].tolist()):
        values = {k: data[k][:, j] for k in ("fixed", "tracked", "contrast")}
        if name not in panel:
            panel[name] = values
        else:
            np.testing.assert_array_equal(values["contrast"], panel[name]["contrast"])


def gather(runs, layers, rows):
    """Verify the selected *slot* on the sealed panel before reading its projection."""
    for run, span in zip(runs, (slice(384), slice(384, None)), strict=True):
        data, _ = report.verified(run)
        np.testing.assert_array_equal(data["paths"], [r["input"] for r in rows[span]])
        names = data["columns"].tolist()
        for exp in read(c.BASE / run / "frozen.json")["runs"]:
            for row, record, targets, hashes in zip(
                rows[span], four.rows(exp), layers[span], data["png_sha256"], strict=True,
            ):
                if (record["full_index"] != row["full_index"]
                        or record["mask"]["sha256"] != row["mask"]["sha256"]):
                    raise ValueError("Different original or feather mask")
                for name, slot in record["choices"].items():
                    if name not in EXTRA:
                        continue
                    if not 0 <= slot < len(record["proposals"]):
                        raise ValueError("Invalid proposal index")
                    selected = record["proposals"][slot]
                    if selected["sha256"] != hashes[names.index(name)]:
                        raise ValueError("Wrong projection for scored composite")
                    key, ref = name + "_layer", selected["layer"]
                    if key in targets and targets[key]["sha256"] != ref["sha256"]:
                        raise ValueError("Projection differs across sealed controls")
                    targets[key] = ref


def load_inputs():
    _, rows = sources.rows()
    extra = [{} for _ in rows]
    stamped = {}
    merged = {}
    expected = None
    for tag, runs in PANELS:
        parts = [tag + "_act_dev", tag + "_act_more"]
        for k in ("dpp_act_base", *parts):
            stamped[k] = digest(c.BASE / k / "evaluation/complete.json")
        for run in runs:
            stamped[run] = digest(c.BASE / run / "evaluation/completion.json")
        data, ids, weights, _ = movement.matched("dpp_act_base", parts)
        np.testing.assert_array_equal(weights, np.ones(2604))
        np.testing.assert_array_equal(data["full_index"], [r["full_index"] for r in rows])
        if expected is None:
            expected = ids
        np.testing.assert_array_equal(ids, expected)
        insert(merged, data)
        gather(runs, extra, rows)
    keys = {k + "_layer" for k in EXTRA}
    if any(set(t) != keys for t in extra):
        raise ValueError("Incomplete projections")
    return rows, extra, merged, expected, stamped


@torch.inference_mode()
def projections(rows, files):
    names = [k + "_layer" for k in EXTRA]
    net = mesh.load()
    labels = []
    chunks = []
    mp, detector = measure.native()
    with detector:
        for i in range(0, len(rows), 8):
            items = list(zip(rows[i:i + 8], files[i:i + 8], strict=True))
            chunks.append(measure.block(items, names, net, detector, mp, labels))
            if not i % 256:
                print("Layers", i, len(rows))
    if len(labels) != 52:
        raise ValueError("Invalid native landmarks")
    return dict(columns=np.array(names), **{
        k: np.concatenate([t[k] for t in chunks]) for k in ("fixed", "tracked", "contrast")
    })


def compare(panel, ids):
    """Use common source support, image-balanced means, and the frozen subject draws."""
    b = Paired(ids, np.ones(len(ids)))
    ref = panel["Original"]
    dplus = panel["Dplus"]
    output = []

    def value(name, metric, first, last):
        a, z = b.ratio(first), b.ratio(last)
        delta = estimate(z - a)
        output.append([name, metric, len(ids), a[0], z[0], delta["mean"], *delta["ci95"]])

    def region(values, key):
        indices = [signals.NAMES.index(k) for k in movement.REGIONS[key]]
        return np.abs(values["fixed"][:, indices] - ref["fixed"][:, indices]).mean(axis=1)

    for name, v in panel.items():
        if name.endswith("_layer"):
            continue
        for j, stat in enumerate(("luma", "chroma")):
            raw = ref["contrast"][:, j]
            base = dplus["contrast"][:, j]
            final = v["contrast"][:, j]
            value(name, stat, base, final)
            value(name, "abs_" + stat, np.abs(base - raw), np.abs(final - raw))
        if name in measure.REFERENCE:
            continue
        layer = panel[name + "_layer"]
        for key in REGIONS:
            value(name, key, region(layer, key), region(v, key))
        value(name, "tracked", layer["tracked"], v["tracked"])
    return output


def main(name, smoke=False):
    start = time.perf_counter()
    dest = c.local(c.BASE / name / "evaluation")
    dest.parent.mkdir(exist_ok=False)
    dest.mkdir()
    rows, extra, panel, ids, stamps = load_inputs()
    if smoke:
        rows, extra, ids = rows[:16], extra[:16], ids[:16]
        panel = {k: {a: x[:16] for a, x in v.items()} for k, v in panel.items()}
    insert(panel, projections(rows, extra))
    arms = [k for k in panel if not k.endswith("_layer")]
    if len(arms) != 14 or len(panel) != 26:
        raise ValueError("Wrong coverage")
    data = compare(panel, ids)
    for tag, sig in stamps.items():
        meta = "complete.json" if "_act_" in tag else "completion.json"
        check(c.BASE / tag / "evaluation" / meta, sig)
    with (dest / "surface.csv").open("x") as f:
        w = csv.writer(f)
        w.writerow(["arm", "metric", "n", "before", "after", "delta", "lo", "hi"])
        w.writerows(data)
    write(dest / "complete.json", dict(
        seals=stamps, n=len(ids), names=arms, smoke=smoke, seconds=time.perf_counter() - start,
        code=digest(__file__), mesh=mesh.HEAD, signals=digest(signals.__file__),
        measure=digest(measure.__file__), sha256=digest(dest / "surface.csv"),
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", type=c.name)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    main(args.name, args.smoke)
