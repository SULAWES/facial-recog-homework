"""Compare sealed development scores across an identical set of sixteen proxies."""

import argparse
from pathlib import Path

import numpy as np

from ..anon import contract as c
from ..protocol import check, digest, read, write
from . import rank, report


def union(left, right):
    a, det_a = left
    b, det_b = right
    for k in (*report.FIXED, *report.CONSTANTS, "full_index"):
        if k != "columns":
            np.testing.assert_array_equal(a[k], b[k], err_msg=k)
    names = ["Dplus", *rank.STANDARD]
    ix = [a["columns"].tolist().index(k) for k in names]
    jx = [b["columns"].tolist().index(k) for k in names]
    if det_a[ix[0]] != det_b[jx[0]]:
        raise ValueError("Historical detection changed")
    data = {k: a[k] for k in (*report.FIXED, *report.CONSTANTS, "full_index")}
    data["columns"] = np.array([*names, *("Fixed" + k for k in names[1:])])
    for k in report.OUT:
        np.testing.assert_array_equal(a[k][:, ix[0]], b[k][:, jx[0]], err_msg=k)
        data[k] = np.concatenate([a[k][:, ix], b[k][:, jx[1:]]], axis=1)
    return data, [*(det_a[i] for i in ix), *(det_b[j] for j in jx[1:])]


def check_plan(run, model):
    lock = read(c.BASE / run / "frozen.json")
    plans = []
    for part, sha in lock["runs"].items():
        base = c.local(c.BASE / c.name(part))
        check(base / "frozen.json", sha)
        check(base / "plan.json", read(base / "frozen.json")["plan.json"])
        plan = read(base / "plan.json")
        if plan["recipe"]["mode"] not in ("standard", "refined"):
            continue
        if (plan["recipe"]["model"] != model or plan["n"] != 384 or plan["prior"]
                or not set(rank.STANDARD) <= set(plan["arms"])):
            raise ValueError("Unmatched checkpoint or comparison budget")
        binding = plan["recipe"]["dependency"]
        check(c.CKPT / model / "complete.json", binding["training"])
        check(c.CKPT / model / "best.pt", binding["best"])
        plans.append(dict(
            order=plan["order"], code=plan["recipe"]["code"]["pipeline.py"],
            rule=plan["recipe"]["code"]["rank.py"], bank=plan["recipe"]["proxy_cache"],
            dependencies={k: v for k, v in binding.items()
                          if k not in ("model", "training", "best", "correction")},
        ))
    if len(plans) != 1:
        raise ValueError("Expected exactly one fixed-budget panel")
    return plans[0]


def main(name, active, control, study):
    inputs = read(c.CKPT / study / "complete.json")["inputs"]
    if set(inputs) != {"dpp_main", "dpp_fixed"}:
        raise ValueError("Unexpected training pair")
    for model, sha in inputs.items():
        check(c.CKPT / model / "complete.json", sha)
    experiments = [active, control]
    pairs = [report.verified(run) for run in experiments]
    if check_plan(active, "dpp_main") != check_plan(control, "dpp_fixed"):
        raise ValueError("One-factor ablation also changed rendering or ranking")
    data, detections = union(*pairs)
    reference = read(c.BASE / active / "evaluation/results.json")
    summary = report.summarize(
        data, detections, reference, "Revealed Val development, one-factor matched comparison"
    )
    dest = c.local(c.BASE / name / "evaluation")
    dest.parent.mkdir(exist_ok=False)
    dest.mkdir(exist_ok=False)
    report.tables(dest, summary)
    write(dest / "complete.json", dict(
        inputs={k: digest(c.BASE / k / "evaluation/completion.json") for k in experiments},
        code=digest(Path(__file__)), study=digest(c.CKPT / study / "complete.json"),
        sha256={f.name: digest(f) for f in dest.iterdir()},
    ))
    print("Verified paired comparison", digest(dest / "complete.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", type=c.name)
    parser.add_argument("active", type=c.name)
    parser.add_argument("control", type=c.name)
    parser.add_argument("--study", type=c.name, default="dpp_semantic")
    opts = parser.parse_args()
    main(opts.name, opts.active, opts.control, opts.study)
