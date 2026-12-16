"""Score the single pre-registered Draw16 arm, then compare with sealed ScoutOld."""

import argparse
import csv
import json
import os
import time

import cv2
import numpy as np
import torch

from ..anon import contract as c
from ..motion_metrics import Paired, estimate
from ..protocol import check, digest, read, write
from . import draw16, report, reuse, score, sources, visual_check

ARM = draw16.ARM


def gate(points, same):
    """Only a development decision, never a filter on individual test outcomes."""
    if type(points) is not int or not 0 <= points <= 7 or not 0 <= same <= 1:
        raise ValueError("Invalid aggregate")
    return points == draw16.GATE["basic"] and same < draw16.GATE["same_below"]


def reference_pair(old, added):
    """The route panel was scored earlier. Do not change its inputs or scores."""
    a, da = old
    b, db = added
    for k in (*report.CONSTANTS, *report.FIXED, "full_index"):
        if k != "columns":
            np.testing.assert_array_equal(a[k], b[k])
    np.testing.assert_array_equal(b["columns"], ["Dplus", ARM])
    j = a["columns"].tolist().index("ScoutOld")
    out = dict(b, columns=np.array(["Dplus", "ScoutOld", ARM]))
    for k in report.OUT:
        np.testing.assert_array_equal(a[k][:, 0], b[k][:, 0])
        out[k] = np.concatenate([a[k][:, [0, j]], b[k][:, [1]]], axis=1)
    if da[0] != db[0]:
        raise ValueError("Changed D+ redetection")
    return out, [da[0], da[j], db[1]]


def proxies(data, items):
    base = c.local(c.BASE / "dpp_route_album")
    index = base / "album/index.html"
    check(index, read(base / "complete.json")["index"])
    text = index.read_text().split(visual_check.TAG)[1].split("</script>")[0]
    roster = reuse.assignments(json.loads(text), 2604)
    result = {k: roster[k][data["full_index"]] for k in ("Dplus", "ScoutOld")}
    np.testing.assert_array_equal(data["full_index"], [r["full_index"] for r in items])
    result[ARM] = np.array([r["proposals"][r["choices"][ARM]]["proxy"] for r in items])
    return result


def describe(folder, data, det, reference, title, items, panel=None):
    stats = report.summarize(data, det, reference, title, panel)
    for metric, values in stats["metrics"].items():
        if values["ScoutOld"] != reference["metrics"][metric]["ScoutOld"]:
            raise ValueError("ScoutOld score drift")
    report.tables(folder, stats)
    y = data["original_classes"][:, 0]
    boot = Paired(data["labels"], np.ones(len(y)))
    weights = reuse.multiplicities(boot)
    p = proxies(data, items)
    values = {k: reuse.rates(boot.idx, ps, weights) for k, ps in p.items()}
    reuse.export(folder / "reuse.csv", values, values["ScoutOld"], len(boot.draw))
    same = estimate(values[ARM]["same"])
    n = int(stats["basic"][ARM]["point"])
    write(folder / "check.json", dict(
        n=len(y), points=n, reuse=same, gate=gate(n, same["mean"]) if len(y) == 384 else None,
        changed=int((p[ARM] != p["ScoutOld"]).sum()), budget={
            "attempted": sum(r["attempted"] for r in items),
            "adapted": sum(r["adapted"] for r in items),
            "expanded": sum(r["expanded"] for r in items),
        },
    ))
    with (folder / "counts.csv").open("x") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "reference", "n", "before", "after", "rescued", "lost",
                         "won_joint", "lost_joint"])
        mask = {k: y == j for j, k in enumerate(report.CLASSES)}
        mask.update(all=np.ones(len(y), bool), hard=np.isin(y, [0, 1, 2, 6]))
        for k, condition in mask.items():
            for j, name in enumerate(("Dplus", "ScoutOld")):
                retained = data["pred_cls"][:, :, 0] == y[:, None]
                joint = retained & ~data["top1_hit"] & (data["cosine"] < report.TAU)
                old, new = retained[:, j], retained[:, 2]
                a, b = joint[:, j], joint[:, 2]
                flags = [old, new, ~old & new, old & ~new, ~a & b, a & ~b]
                writer.writerow([k, name, int(condition.sum()),
                                 *(int((condition & t).sum()) for t in flags)])


@torch.inference_mode()
def run(name, experiment, prior):
    os.umask(0o077)
    start = time.perf_counter()
    full, all_rows = sources.rows()
    plan, items = draw16.reopen(experiment, all_rows)
    if bool(plan["prior"]) != bool(prior):
        raise ValueError("Unmatched cohort")
    route = "dpp_route_full" if prior else "dpp_route_eval"
    history = "val_clean" if prior else "dp_clean"
    rows = all_rows[384:] if prior else all_rows[:384]
    prev, routes = None, [route]
    if prior:
        parent = c.local(c.BASE / prior)
        previous = read(parent / "frozen.json")
        prev = digest(parent / "evaluation/completion.json")
        if (previous["prior"] or previous["runs"] != {plan["prior_run"]: plan["prior"]}
                or read(parent / "evaluation/check.json")["gate"] is not True):
            raise ValueError("Missing successful development comparison")
        routes.append("dpp_route_eval")
    signatures = {k: digest(c.BASE / k / "evaluation/completion.json") for k in routes}
    token = digest(c.BASE / experiment / "frozen.json")
    root = c.local(c.BASE / name)
    root.mkdir(exist_ok=False)
    write(root / "frozen.json", dict(
        arms=[ARM], n=len(items), prior=prior, prior_sha256=prev, runs={experiment: token},
        threshold=score.TAU, source=history, comparisons=signatures, code=digest(__file__),
        album=digest(c.BASE / "dpp_route_album/complete.json"),
    ))
    seal = digest(root / "frozen.json")
    dest = root / "evaluation"
    dest.mkdir()
    orig, base, det, _ = score.reference(full, rows, history)
    new, added = score.assess(
        dest, items, [ARM], orig, [full[t["full_index"]] for t in rows], base["gallery"],
    )
    data = score.assemble(base, new, [ARM])
    detections = [det, *added]
    (dest / "Dplus").mkdir()
    write(dest / "Dplus/redetection.json", det)
    with (dest / "predictions.npz").open("xb") as f:
        np.savez_compressed(f, **data)
    active = reference_pair(report.verified(route), (data, detections))
    ref = c.BASE / route / "evaluation"
    describe(dest, *active, read(ref / "results.json"),
             "Val complement" if prior else "Val development (design weights)", items)
    if prior:
        first = reference_pair(report.verified(routes[1]), report.verified(prior))
        check(c.BASE / prior / "evaluation/completion.json", prev)
        table, counts, sorted_panel = report.merge(first, active, full)
        _, dev = draw16.reopen(plan["prior_run"], all_rows)
        describe(dest / "census", table, counts, read(ref / "census/results.json"),
                 "Revealed Val census", [*dev, *items], sorted_panel)
    for k, value in signatures.items():
        check(c.BASE / k / "evaluation/completion.json", value)
    check(c.BASE / experiment / "frozen.json", token)
    check(root / "frozen.json", seal)
    write(dest / "completion.json", dict(
        frozen=seal, elapsed_seconds=time.perf_counter() - start,
        code=digest(__file__), scorer=digest(score.__file__), statistics=digest(report.__file__),
        sha256={str(f.relative_to(dest)): digest(f) for f in dest.rglob("*") if f.is_file()},
    ))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", type=c.name)
    ap.add_argument("experiment", type=c.name)
    ap.add_argument("--prior", type=c.name)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    run(args.name, args.experiment, args.prior)
