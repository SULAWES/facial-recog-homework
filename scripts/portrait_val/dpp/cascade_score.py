"""Offline comparison of the locked cascade with the two archived search budgets."""

import argparse
import time

import cv2
import numpy as np
import torch

from ..anon import contract as c
from ..protocol import check, digest, read, write
from . import cascade, report, score, sources


def join(primary, extra):
    data, det = primary
    names = ["Dplus", *cascade.ARMS[:2]]
    indices = [data["columns"].tolist().index(name) for name in names]
    out = {k: data[k] for k in (*report.CONSTANTS, *report.FIXED, "full_index")}
    out["columns"] = np.array([*names, *cascade.NEW])
    for k in report.OUT:
        if extra[k].shape[:2] != (len(data["paths"]), len(cascade.NEW)):
            raise ValueError("Missing rows or endpoints")
        out[k] = np.concatenate([data[k][:, indices], extra[k]], axis=1)
    return out, [det[j] for j in indices]


def verify_old(summary, reference):
    for k, values in reference["metrics"].items():
        for arm in cascade.ARMS[:2]:
            if summary["metrics"][k][arm] != values[arm]:
                raise ValueError("Changed reference estimate")


@torch.inference_mode()
def run(name, choices, prior):
    start = time.perf_counter()
    plan, items = cascade.reopen(choices)
    if bool(plan["prior"]) != bool(prior):
        raise ValueError("Wrong cohort")
    full, rows = sources.rows()
    rows = rows[384:] if prior else rows[:384]
    cascade.validate(items, rows)
    tag = "dpp_full" if prior else "dpp_dev"
    primary = c.local(c.BASE / tag)
    stamp = digest(primary / "evaluation/completion.json")
    parent = read(primary / "frozen.json")
    if any(parent["runs"][k] != h for k, h in plan["parents"].items()):
        raise ValueError("Mismatched reference")
    prev = None
    if prior:
        p = c.local(c.BASE / prior)
        prev = digest(p / "evaluation/completion.json")
        old = read(p / "frozen.json")
        if (old["runs"] != {plan["prior"]: plan["prior_sha"]} or old["prior"]
                or old["primary"] != parent["prior"]):
            raise ValueError("Wrong development pair")
    root = c.local(c.BASE / name)
    root.mkdir(exist_ok=False)
    lock = dict(
        arms=list(cascade.ARMS), n=len(items), prior=prior, prior_sha256=prev,
        primary=tag, primary_sha256=stamp, threshold=score.TAU,
        runs={choices: digest(c.BASE / choices / "frozen.json")},
    )
    write(root / "frozen.json", lock)
    frozen = digest(root / "frozen.json")
    panel = report.verified(tag)
    base = panel[0]
    np.testing.assert_array_equal(base["paths"], [r["input"] for r in items])
    source = "val_clean" if prior else "dp_clean"
    original, hist, _, _ = score.reference(full, rows, source)
    for k in (*report.FIXED, "gallery", "full_index"):
        np.testing.assert_array_equal(base[k], hist[k])
    dest = root / "evaluation"
    dest.mkdir()
    extra, det = score.assess(
        dest, items, list(cascade.NEW), original,
        [full[r["full_index"]] for r in items], base["gallery"],
    )
    data, detections = join(panel, extra)
    for i, arm in enumerate(cascade.ARMS, 1):
        np.testing.assert_array_equal(data["png_sha256"][:, i], [r[arm]["sha256"] for r in items])
    for arm, stats in zip(data["columns"][:3], detections, strict=True):
        (dest / arm).mkdir()
        write(dest / arm / "redetection.json", stats)
    detections.extend(det)
    with (dest / "predictions.npz").open("xb") as f:
        np.savez_compressed(f, **data)

    def emit(folder, table, counts, text, sorted_panel=None):
        reference = read(primary / "evaluation" / folder / "results.json")
        summary = report.summarize(table, counts, reference, text, sorted_panel)
        verify_old(summary, reference)
        report.tables(dest / folder, summary)

    emit(".", data, detections, "Complement" if prior else "Development (design weights)")
    if prior:
        dev = report.verified(prior)
        check(c.BASE / prior / "evaluation/completion.json", prev)
        merged, dets, sorted_panel = report.merge(dev, (data, detections), full)
        emit("census", merged, dets, "Revealed Val census", sorted_panel)
    check(root / "frozen.json", frozen)
    check(primary / "evaluation/completion.json", stamp)
    check(c.BASE / choices / "frozen.json", lock["runs"][choices])
    write(dest / "completion.json", dict(
        frozen=frozen, elapsed_seconds=time.perf_counter() - start,
        code=digest(__file__), scorer=digest(score.__file__), statistics=digest(report.__file__),
        sha256={str(f.relative_to(dest)): digest(f) for f in dest.rglob("*") if f.is_file()},
    ))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", type=c.name)
    ap.add_argument("choices", type=c.name)
    ap.add_argument("--prior", type=c.name)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    args = ap.parse_args()
    run(args.name, args.choices, args.prior)
