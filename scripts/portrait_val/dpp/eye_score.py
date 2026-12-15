"""Score only the sealed extra endpoint. Preserve both D+ and Scout exactly."""

import argparse
import time

import cv2
import numpy as np
import torch

from ..anon import contract as c
from ..protocol import check, digest, read, write
from . import eye_stage, report, score, sources


def combine(primary, new):
    data, detections = primary
    ix = [data["columns"].tolist().index(k) for k in ("Dplus", "Scout")]
    out = {k: data[k] for k in (*report.FIXED, *report.CONSTANTS, "full_index")}
    out["columns"] = np.array(["Dplus", *eye_stage.ARMS])
    for k in report.OUT:
        if new[k].shape[:2] != (len(data["paths"]), 1):
            raise ValueError("Incomplete extension")
        out[k] = np.concatenate([data[k][:, ix], new[k]], axis=1)
    return out, [detections[j] for j in ix]


def compare(base, combined):
    for k, values in base["metrics"].items():
        if combined["metrics"][k]["Scout"] != values["Scout"]:
            raise ValueError(f"Staged parent metric drift in {k}")
    if base["scratch_matrix"]["Scout"] != combined["scratch_matrix"]["Scout"]:
        raise ValueError("Staged parent confusion matrix drift")


@torch.inference_mode()
def run(name, experiment, primary, prior):
    start = time.perf_counter()
    full, rows = sources.rows()
    plan, items = eye_stage.reopen(experiment, rows)
    if bool(plan["prior"]) != bool(prior):
        raise ValueError("Wrong subset")
    main = c.local(c.BASE / primary)
    main_seal = digest(main / "evaluation/completion.json")
    main_input = read(main / "frozen.json")
    if main_input["runs"][plan["parent"]] != plan["parent_sha256"]:
        raise ValueError("Wrong parent panel")
    parent_sha = None
    if prior:
        parent = c.local(c.BASE / prior)
        parent_sha = digest(parent / "evaluation/completion.json")
        previous = read(parent / "frozen.json")
        if (previous["runs"] != {plan["prior_run"]: plan["prior"]}
                or main_input["prior"] != previous["primary"] or previous["prior"]):
            raise ValueError("Dev pair changed")
    lock = dict(
        arms=list(eye_stage.ARMS), n=len(items), prior=prior, prior_sha256=parent_sha,
        primary=primary, primary_sha256=main_seal,
        runs={experiment: digest(c.BASE / experiment / "frozen.json")}, threshold=score.TAU,
    )
    root = c.local(c.BASE / name)
    root.mkdir(exist_ok=False)
    write(root / "frozen.json", lock)
    stamp = digest(root / "frozen.json")
    print("Locked", name, stamp)
    parent_data = report.verified(primary)
    old = parent_data[0]
    np.testing.assert_array_equal(old["paths"], [r["input"] for r in items])
    np.testing.assert_array_equal(old["full_index"], [r["full_index"] for r in items])
    np.testing.assert_array_equal(
        old["png_sha256"][:, old["columns"].tolist().index("Scout")],
        [r["Scout"]["sha256"] for r in items],
    )
    dest = root / "evaluation"
    dest.mkdir()
    source = "val_clean" if prior else "dp_clean"
    reference, base, _, expected = score.reference(
        full, rows[384:] if prior else rows[:384], source
    )
    for k in (*report.FIXED, "gallery"):
        np.testing.assert_array_equal(base[k], old[k])
    new, det = score.assess(
        dest, items, ["ScoutEye"], reference, [full[r["full_index"]] for r in items], old["gallery"]
    )
    data, detections = combine(parent_data, new)
    for key, stats in zip(("Dplus", "Scout"), detections, strict=True):
        (dest / key).mkdir()
        write(dest / key / "redetection.json", stats)
    detections.extend(det)
    with (dest / "predictions.npz").open("xb") as f:
        np.savez_compressed(f, **data)
    cohort = "Val complement (uniform)" if prior else "Val development (design weights)"
    summary = report.summarize(data, detections, expected, cohort)
    compare(read(main / "evaluation/results.json"), summary)
    report.tables(dest, summary)
    if prior:
        before = report.verified(prior)
        check(c.BASE / prior / "evaluation/completion.json", parent_sha)
        joined, dets, panel = report.merge(before, (data, detections), full)
        old_census = read(main / "evaluation/census/results.json")
        combined = report.summarize(joined, dets, old_census, "Revealed Val census", panel)
        compare(old_census, combined)
        report.tables(dest / "census", combined)
    check(root / "frozen.json", stamp)
    check(main / "evaluation/completion.json", main_seal)
    check(c.BASE / experiment / "frozen.json", lock["runs"][experiment])
    write(dest / "completion.json", dict(
        frozen=stamp, elapsed_seconds=time.perf_counter() - start,
        code=digest(__file__), scorer=digest(score.__file__), statistics=digest(report.__file__),
        sha256={str(f.relative_to(dest)): digest(f) for f in dest.rglob("*") if f.is_file()},
    ))
    print("Completed", digest(dest / "completion.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("name", "experiment", "primary"):
        parser.add_argument(key, type=c.name)
    parser.add_argument("--prior", type=c.name)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    args = parser.parse_args()
    run(args.name, args.experiment, args.primary, args.prior)
