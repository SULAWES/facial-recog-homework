"""Isolated post-publication ceilings on actually decoded proposals. No per-slot export."""

import argparse
import hashlib
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .. import direct384 as direct
from ..anon import contract as c
from ..evaluate import CLASSES, HISTORY, TAU, predictions
from ..motion_metrics import Paired, estimate, transitions
from ..protocol import check, digest, write
from . import rank, review, sources

SLICES = {"Balanced": slice(16), "Fast": slice(16, 20), "Scout": slice(20, 24)}


def collect(rows, runs):
    """Derive the frozen first-pair decision from the original independent scores only."""
    inputs, mask = [], []
    choices = {k: [] for k in SLICES}
    first = {k: [] for k in ("Fast", "Scout")}
    for i, row in enumerate(rows):
        trials = []
        actual = []
        for key, section in SLICES.items():
            src = runs["standard" if key == "Balanced" else key.lower()][i]
            items = src["proposals"]
            width = len(range(*section.indices(24)))
            if len(items) not in ((16,) if width == 16 else (2, 4)):
                raise ValueError("Changed candidate count")
            choices[key].append(src["choices"][key])
            if rank.best(items, "Balanced") != choices[key][-1]:
                raise ValueError("Failed independent policy replay")
            if key in first:
                first[key].append(rank.best(items[:2], "Balanced"))
            # The frozen scorer skips entries with no PNG. Mask out these cells in every rate.
            trials.extend(items + [{}] * (width - len(items)))
            actual.extend([True] * len(items) + [False] * (width - len(items)))
        inputs.append(dict(candidates=trials, box=row["box"], five=row["five"]))
        mask.append(actual)
    return inputs, np.array(mask), {k: np.array(v) for k, v in choices.items()}, first


def summary(labels, y, agreements, matches, cosine, hit, valid, selected, initial=None):
    n = len(y)
    i = np.arange(n)
    if (matches.shape != valid.shape or not valid[i, selected].all()
            or not valid.any(1).all() or agreements.shape[:2] != valid.shape):
        raise ValueError("Unattempted or missing winner")
    boot = Paired(labels, np.ones(n))
    safe = (cosine < TAU) & ~hit
    success = matches & safe
    chosen = success[i, selected]
    ceilings = dict(
        ecr=(valid & matches).any(1), joint=(valid & success).any(1),
        top1_min=(~valid | hit).all(1), tar_min=(~valid | (cosine >= TAU)).all(1),
        safe=(valid & safe).any(1),
        mean_peak_5=np.where(valid, agreements.mean(-1), 0).max(1),
        picked_joint=chosen, picked_ecr=matches[i, selected],
        fraction_success=(valid & success).sum(1) / valid.sum(1),
    )
    classes, per_class = {}, []
    for j, name in enumerate(CLASSES):
        mask = y == j
        per_class.append(boot.ratio(ceilings["ecr"], mask))
        classes[name] = dict(
            n=int(mask.sum()), kept=int((mask & ceilings["picked_ecr"]).sum()),
            reachable=int((mask & ceilings["ecr"]).sum()),
            joint=int((mask & ceilings["joint"]).sum()),
            missed=int((mask & ceilings["joint"] & ~chosen).sum()),
            lost_class_with_safe_option=int(
                (mask & ceilings["joint"] & ~ceilings["picked_ecr"]).sum()
            ),
        )
    metrics = {k: estimate(boot.ratio(a)) for k, a in ceilings.items()}
    metrics["macro"] = estimate(np.mean(per_class, axis=0))
    result = dict(n=n, proposals=int(valid.sum()), metrics=metrics, classes=classes)
    if initial is not None:
        # A retrospective decomposition only. Neither rule here is timed as a new method.
        initial = np.asarray(initial)
        expanded = valid.sum(1) > 2
        if ((initial < 0) | (initial >= 2) | (~expanded & (selected != initial))).any():
            raise ValueError("Invalid first-pair control")
        results = {}
        for key, v in {"joint": success, "ecr": matches, "tar": cosine >= TAU}.items():
            a, b = v[i, initial], v[i, selected]
            counts = transitions(np.ones(n, bool), a, b, expanded)
            counts["became_true"] = counts.pop("rescued")
            counts["became_false"] = counts.pop("lost")
            results[key] = dict(
                before=estimate(boot.ratio(a)), after=estimate(boot.ratio(b)),
                change=estimate(boot.ratio(b) - boot.ratio(a)),
                expanded=counts,
            )
        result["expansion"] = results
    return result


@torch.inference_mode()
def main(name, run):
    start = time.perf_counter()
    dest = c.local(c.BASE / name / "evaluation")
    dest.parent.mkdir(exist_ok=False)
    dest.mkdir(exist_ok=False)
    _, rows = sources.rows()
    runs, _, panel, seals = review.read_all(run, rows)
    inputs, valid, choices, first = collect(rows, runs)
    raw = np.array([*choices.values(), *first.values()], dtype="<i4")
    write(dest / "protocol.json", dict(
        scores=seals, code=digest(__file__), rule=digest(rank.__file__),
        n=len(rows), count=valid.sum(0).tolist(),
        decision=hashlib.sha256(raw.tobytes()).hexdigest(),
    ))
    print("Post-seal candidates only", int(valid.sum()), digest(dest / "protocol.json"))
    original = dict(labels=panel["labels"], features=panel["original_features"])
    data, _, head = predictions(
        inputs, original, candidates=Path("."), history=direct.ARCHIVE / HISTORY
    )
    np.testing.assert_array_equal(head, panel["gallery"])
    labels, y = panel["labels"], panel["original_classes"]
    match = data["pred_cls"] == y[:, None]
    results = {}
    for key, section in SLICES.items():
        j = panel["columns"].tolist().index(key)
        selected = choices[key]
        indices = (np.arange(len(rows)), selected + (section.start or 0))
        for k in ("top1_hit", "pred_cls"):
            np.testing.assert_array_equal(data[k][indices], panel[k][:, j])
        np.testing.assert_array_equal(data["cosine"][indices] >= TAU, panel["cosine"][:, j] >= TAU)
        result = summary(
            labels, y[:, 0], match[:, section], match[:, section, 0],
            data["cosine"][:, section], data["top1_hit"][:, section],
            valid[:, section], selected, first.get(key),
        )
        results[key] = result
        print(key, {k: round(v["mean"], 5) for k, v in result["metrics"].items()})
    for source, seal in seals.items():
        check(c.BASE / source / "evaluation/completion.json", seal)
    write(dest / "results.json", dict(
        protocol=digest(dest / "protocol.json"), results=results,
        seconds=time.perf_counter() - start, peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    ))
    print("Saved aggregate bounds", digest(dest / "results.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", type=c.name)
    parser.add_argument("run", type=c.name)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    args = parser.parse_args()
    main(args.name, args.run)
