"""Post-seal 16-proxy ablation on the complement and uniformly weighted census."""

import argparse
import csv

import numpy as np

from ..anon import contract as c
from ..motion_metrics import transitions
from ..protocol import check, digest, read, write
from . import diagnose, paired_control, rank, report, sources


def generation(name, expected):
    root = c.local(c.BASE / c.name(name))
    check(root / "frozen.json", expected)
    check(root / "plan.json", read(root / "frozen.json")["plan.json"])
    return read(root / "plan.json")


def verify_child(plan, parent, token):
    if (parent["n"] != 384 or parent["prior"] or plan["n"] != 2220
            or plan["prior"] != token or plan["recipe"] != parent["recipe"]
            or plan["arms"] != parent["arms"] or len(plan["order"]) != 2220):
        raise ValueError("Not the continuation of the development experiment")


def continuation(dev, more):
    """Require the whole evaluation and each generation to name the correct parent."""
    old, new = (c.local(c.BASE / c.name(k)) for k in (dev, more))
    prev, lock = (read(p / "frozen.json") for p in (old, new))
    if (lock["prior"] != dev or prev["prior"] or lock["n"] != 2220
            or prev["n"] != 384 or lock["arms"] != prev["arms"]):
        raise ValueError("Unexpected cohort")
    check(old / "evaluation/completion.json", lock["prior_sha256"])
    parents, orders = {}, []
    for run, token in lock["runs"].items():
        plan = generation(run, token)
        key = plan["prior_run"]
        if key not in prev["runs"] or key in parents:
            raise ValueError("Unexpected parent budget")
        parents[key] = prev["runs"][key]
        verify_child(plan, generation(key, parents[key]), parents[key])
        if set(rank.STANDARD) <= set(plan["arms"]):
            orders.append(plan["order"])
    if parents != prev["runs"] or len(orders) != 1:
        raise ValueError("Missing fixed-budget run")
    return orders[0]


def changes(data, groups):
    """Absolute and paired unweighted counts. Never export individual assignments."""
    names = list(data["columns"])
    source = data["original_classes"][:, 0]
    pred = data["pred_cls"][:, :, 0]
    joint = (pred == source[:, None]) & ~data["top1_hit"] & (data["cosine"] < report.TAU)
    for tag, mask in groups.items():
        for arm in rank.STANDARD:
            j = names.index("Fixed" + arm)
            for origin in ("Dplus", arm):
                a = names.index(origin)
                stats = transitions(source, pred[:, a], pred[:, j], mask)
                before, after = joint[:, a], joint[:, j]
                yield [tag, origin, names[j], stats["n"], stats["before"], stats["after"],
                       stats["rescued"], stats["lost"], int((mask & ~before & after).sum()),
                       int((mask & before & ~after).sum())]


def emit(dest, data, det, ref, cohort, full=None):
    summary = report.summarize(
        data, det, ref, cohort, full,
    )
    for key in ("Dplus", *rank.STANDARD):
        for metric in ref["metrics"]:
            if summary["metrics"][metric][key] != ref["metrics"][metric][key]:
                raise ValueError("Changed main panel")
    report.tables(dest, summary)
    y = data["original_classes"][:, 0]
    groups = {k: y == i for i, k in enumerate(report.CLASSES)}
    groups.update(diagnose.strata(diagnose.source_info("dpp_sources", data["full_index"])))
    groups["hard"] = np.isin(y, [report.CLASSES.index(k) for k in report.HARD])
    groups["all"] = np.ones(len(y), bool)
    with (dest / "changes.csv").open("x") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "reference", "arm", "n", "before", "after",
                         "rescued", "lost", "won_joint", "lost_joint"])
        writer.writerows(changes(data, groups))
    with (dest / "goals.csv").open("x") as f:
        writer = csv.writer(f)
        writer.writerow(["arm", "valid", *range(8)])
        for arm in summary["columns"]:
            values = summary["basic"][arm]
            writer.writerow([arm, values["valid"], *values["histogram"]])


def run(name, previous, active, control):
    parent = c.local(c.BASE / previous / "evaluation")
    stamp = read(parent / "complete.json")
    check(paired_control.__file__, stamp["code"])
    for key, token in stamp["sha256"].items():
        check(parent / key, token)
    study = c.local(c.CKPT / "dpp_semantic/complete.json")
    check(study, stamp["study"])
    for model, token in read(study)["inputs"].items():
        check(c.CKPT / model / "complete.json", token)
    a, b = (c.name(s) for s in (active, control))
    left, right = (read(c.BASE / part / "frozen.json")["prior"] for part in (a, b))
    prior = {k: digest(c.BASE / k / "evaluation/completion.json") for k in (left, right)}
    if prior != stamp["inputs"] or len(prior) != 2:
        raise ValueError("Mismatched development pair")
    if (paired_control.check_plan(left, "dpp_main")
            != paired_control.check_plan(right, "dpp_fixed")
            or continuation(left, a) != continuation(right, b)):
        raise ValueError("Unmatched generation plans")
    tokens = {k: digest(c.BASE / k / "evaluation/completion.json") for k in [left, right, a, b]}
    dev = paired_control.union(report.verified(left), report.verified(right))
    extra = paired_control.union(report.verified(a), report.verified(b))
    full, _ = sources.rows()
    data, det, panel = report.merge(dev, extra, full)
    dest = c.local(c.BASE / name / "evaluation")
    dest.parent.mkdir(exist_ok=False)
    dest.mkdir()
    base = c.BASE / a / "evaluation"
    emit(dest, *extra, read(base / "results.json"), "Paired Val complement")
    emit(dest / "dev", *dev, read(parent / "results.json"), "Revealed Val development")
    for file in ("paired.csv", "summary.csv", "confusion.csv"):
        check(dest / "dev" / file, stamp["sha256"][file])
    emit(dest / "census", data, det, read(base / "census/results.json"), "Paired Val census", panel)
    for k, token in tokens.items():
        check(c.BASE / k / "evaluation/completion.json", token)
    write(dest / "complete.json", dict(
        code=digest(__file__), previous=digest(parent / "complete.json"), inputs=tokens,
        sha256={str(f.relative_to(dest)): digest(f) for f in dest.rglob("*") if f.is_file()},
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", type=c.name)
    parser.add_argument("--previous", type=c.name, default="dpp_fixed_pair")
    parser.add_argument("--active", type=c.name, default="dpp_full")
    parser.add_argument("--control", type=c.name, default="dpp_fixed_full")
    opts = parser.parse_args()
    run(opts.name, opts.previous, opts.active, opts.control)
