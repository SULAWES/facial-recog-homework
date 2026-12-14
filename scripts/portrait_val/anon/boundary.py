"""Post-seal measurement of local contrast at the same feather line.

Only compare images with identical support. Neither a measure of realism nor a
criterion for choosing which proxy to render. The original is a reference for
local gradients, not a target for reconstruction.
"""

import argparse
from itertools import combinations

import numpy as np
from PIL import Image

from .. import direct384 as direct
from ..motion_metrics import Paired, estimate
from ..protocol import check, digest, load_png, write
from . import contract as c
from . import four, validation


def crossing(alpha):
    """Return flattened endpoints of each 4-neighbour crossing exactly once."""
    if alpha.ndim != 2 or alpha.dtype != np.uint8:
        raise ValueError("Expected a byte matte")
    inside = alpha >= 128
    y, x = np.nonzero(inside[:, 1:] != inside[:, :-1])
    horizontal = y * inside.shape[1] + x
    vertical = np.flatnonzero(inside[1:] != inside[:-1])
    if len(horizontal) + len(vertical) == 0:
        raise ValueError("Undefined midline contrast")
    return np.r_[horizontal, vertical], np.r_[horizontal + 1, vertical + inside.shape[1]]


def contrast(rgb, edges):
    """Absolute luma and average absolute channel-minus-luma steps in 8-bit units."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected a byte RGB canvas")
    flat = rgb.reshape(-1, 3)
    step = flat[edges[0]].astype(float) - flat[edges[1]]
    y = step @ [0.299, 0.587, 0.114]
    return [float(np.abs(y).mean()), float(np.abs(step - y[:, None]).mean())]


def summarize(raw, names, boot):
    """Average inside one image before applying the existing image weights."""
    values = np.asarray(raw)
    if values.shape != (len(boot.w), len(names), 2):
        raise ValueError("Incomplete contrast panel")
    result = {}
    for j, metric in enumerate(("luma", "chroma")):
        draws = {k: boot.ratio(values[:, i, j]) for i, k in enumerate(names)}
        for a, b in combinations(names, 2):
            draws[f"{b}-{a}"] = draws[b] - draws[a]
        result[metric] = {k: estimate(x) for k, x in draws.items()}
    return result


def measure(run, control=None):
    base = c.local(c.BASE / run)
    report, seal = validation.verified(base)
    if control is None:
        _, _, original = direct.inputs()
        plan, rows = c.sealed(run, original)
        arms = plan["arms"]
    else:
        check(c.BASE / control / "frozen.json", seal["four"])
        rows = four.rows(run)
        extra = four.bind(control, run, rows)
        for r, ref in zip(rows, extra, strict=True):
            r["Four"] = ref
        arms = report["columns"]
    if report["n"] != len(rows) or len(rows) != (384 if control is None else 2220):
        raise ValueError("Unexpected denominator")
    with np.load(base / "evaluation/predictions.npz") as z:
        np.testing.assert_array_equal(z["paths"], [t["input"] for t in rows])
        np.testing.assert_array_equal(z["columns"], report["columns"])
        for key in arms:
            j = report["columns"].index(key)
            np.testing.assert_array_equal(z["png_sha256"][:, j], [t[key]["sha256"] for t in rows])
        boot = Paired(z["labels"], z["weights"])

    raw, counts = [], []
    outside = 0
    for i, row in enumerate(rows):
        # Earlier stages store the source geometry in the bound historical list.
        src = direct.canvas(row if control else original[i])[0]
        mask = row["mask"]
        check(mask["png"], mask["sha256"])
        with Image.open(mask["png"]) as image:
            alpha = np.array(image)
        if alpha.shape != src.shape[:2]:
            raise ValueError("Matte canvas changed")
        edges = crossing(alpha)
        counts.append(len(edges[0]))
        keep = alpha == 0
        outside += int(keep.sum())
        values = [contrast(src, edges)]
        for name in arms:
            ref = row[name]
            out = load_png(ref["png"], ref["sha256"])
            np.testing.assert_array_equal(out[keep], src[keep])
            values.append(contrast(out, edges))
        raw.append(values)
    result = dict(
        official=digest(base / "evaluation/completion.json"),
        code=digest(__file__),
        outside=outside,
        n=len(counts),
        edges=sum(counts),
        minimum=min(counts),
        arms=arms,
        contrast=summarize(raw, ["source", *arms], boot),
    )
    dest = base / "boundary.json"
    write(dest, result)
    print(run, result["n"], result["edges"], result["minimum"], digest(dest), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=c.name)
    parser.add_argument("--four", type=c.name, help="Precommitted control for Val complement")
    args = parser.parse_args()
    measure(args.run, args.four)
