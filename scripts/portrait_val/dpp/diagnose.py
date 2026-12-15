"""Offline only. Aggregate ceilings on the 41,664 historical D+ candidates.

Never materialize oracle winners, formal per-candidate predictions or features.
The only outputs are aggregate statistics inside an evaluation directory.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from .. import direct384 as direct
from ..anon import contract as c
from ..anon import holdout
from ..evaluate import CLASSES, HISTORY, MODELS, TAU, predictions
from ..motion_metrics import Paired, estimate
from ..protocol import check, digest, read, write
from ..score_direct384 import top_five
from . import signals, sources


def source_info(exp, ids):
    root = c.local(c.BASE / c.name(exp))
    stamp = read(root / "complete.json")
    check(root / "sources.npz", stamp["sha256"])
    check(signals.__file__, stamp["signals"])
    if stamp["archive"] != sources.ARCHIVES:
        raise ValueError("Not the historical cohort")
    with np.load(root / "sources.npz", allow_pickle=False) as f:
        np.testing.assert_array_equal(np.sort(f["full_index"]), np.arange(2604))
        order = np.argsort(f["full_index"])[ids]
        return {k: f[k][order] for k in f.files}


def strata(aux):
    agree = aux["vit7"].argmax(1) == aux["plus7"].argmax(1)
    g = aux["g"]
    return dict(
        argmax_same=agree, argmax_different=~agree, low=g < 0.10,
        medium=(g >= 0.10) & (g < 0.45), high=g >= 0.45,
    )


def compare(d, aux, before, after):
    """Use the original-image pair only for grouping. Same identity draws on both arms."""
    boot = Paired(d["labels"], d["weights"])
    main = d["original_classes"][:, 0]
    v = aux["vit7"].argmax(1)
    p = aux["plus7"].argmax(1)
    y0, y1 = (d["pred_cls"][:, j, 0] for j in (before, after))
    groups = {**strata(aux), "vit_official_same": v == main, "vit_official_different": v != main}
    data = {}
    for k, mask in groups.items():
        e0 = boot.ratio(y0 == main, mask)
        e1 = boot.ratio(y1 == main, mask)
        data[k] = dict(
            n=int(mask.sum()), before=estimate(e0), after=estimate(e1), change=estimate(e1 - e0),
            toward_vit=estimate(boot.ratio(y1 == v, mask) - boot.ratio(y0 == v, mask)),
            toward_plus=estimate(boot.ratio(y1 == p, mask) - boot.ratio(y0 == p, mask)),
            vit_agreement=estimate(boot.ratio(v == main, mask)),
            plus_agreement=estimate(boot.ratio(p == main, mask)),
        )
    return data


def history(run):
    folder = c.BASE / run / "evaluation"
    seal = read(folder / "completion.json")
    check(folder.parent / "frozen.json", seal["frozen"])
    check(folder / "predictions.npz", seal["sha256"]["predictions.npz"])
    with np.load(folder / "predictions.npz", allow_pickle=False) as z:
        return dict(z)


def teacher_groups(root, name):
    _, items = sources.rows()
    aux = source_info(name, [t["full_index"] for t in items])
    dev, more = [history(k) for k in sources.ARCHIVES]
    np.testing.assert_array_equal(np.r_[dev["paths"], more["paths"]], [r["input"] for r in items])
    np.testing.assert_array_equal(more["columns"], ["First0", "First", "Four", "Dplus"])
    extra = {k: v[384:] for k, v in aux.items()}
    original = more["original_classes"][:, 0]
    vit = extra["vit7"].argmax(1)
    plus = extra["plus7"].argmax(1)
    by_class = {}
    for i, key in enumerate(CLASSES):
        group = original == i
        by_class[key] = dict(
            n=int(group.sum()), vit=int((vit[group] == i).sum()),
            plus=int((plus[group] == i).sum()),
            mean_g=float(extra["g"][group].mean()),
            distribution_vit=np.bincount(vit[group], minlength=7).tolist(),
            distribution_plus=np.bincount(plus[group], minlength=7).tolist(),
        )
    result = dict(
        source=digest(c.BASE / name / "complete.json"), code=digest(__file__),
        population="complement", per_class=by_class,
        overall={k: np.mean(extra[k], 0).tolist() for k in (
            "mass", "unknown", "contempt", "js", "g", "h_vit", "h_plus", "h9"
        )},
        residual=compare(more, extra, 0, 1), selection=compare(more, extra, 1, 3),
    )
    write(root / "teacher.json", result)
    print("Residual transfer", {
        k: (v["n"], v["change"]["mean"]) for k, v in result["residual"].items()
    })


def upper(d, indices, y, choice, w, n):
    """Different events have different ceilings. No single oracle image is implied."""
    sub = np.asarray(indices)
    rows = np.arange(len(sub))
    match = d["pred_cls"][sub, :n] == y[sub, None]
    primary = match[:, :, 0]
    safe = (d["cosine"][sub, :n] < TAU) & ~d["top1_hit"][sub, :n]
    success = primary & safe
    labels = y[sub, 0]
    picked = choice[sub]
    all_match = d["pred_cls"][sub, :, 0] == labels[:, None]
    released = all_match[rows, picked]
    rel_safe = (d["cosine"][sub, picked] < TAU) & ~d["top1_hit"][sub, picked]
    au = np.abs(d["au"][sub] - d["ref_au"][sub, None]).mean(-1)
    strict = success & (au[:, :n] <= au[rows, picked, None])
    joint = success.any(1)
    by_class = {}
    for j, key in enumerate(CLASSES):
        m = labels == j
        by_class[key] = dict(
            n=int(m.sum()), released=int(released[m].sum()),
            attainable=int(primary[m].any(1).sum()), safe_match=int(joint[m].sum()),
            missed_safe=int((joint[m] & ~released[m]).sum()),
            missed_no_worse_au=int((strict[m].any(1) & ~released[m]).sum()),
            ceiling=float(np.average(primary[m].any(1), weights=w[m])),
        )

    def rate(v):
        return float(np.average(v, weights=w))

    return dict(
        n=len(sub), width=n, ecr=rate(primary.any(1)),
        macro=float(np.mean([v["ceiling"] for v in by_class.values()])),
        top1_min=rate(d["top1_hit"][sub, :n].all(1)),
        tar_min=rate((d["cosine"][sub, :n] >= TAU).all(1)),
        joint=rate(joint), safe=rate(safe.any(1)), released_joint=rate(released & rel_safe),
        safe_missed=int((joint & ~(released & rel_safe)).sum()),
        safe_missed_ecr=int((joint & ~released).sum()),
        strict_missed=int((strict.any(1) & ~released).sum()),
        mean_peak_5=rate(match.mean(-1).max(1)), by_class=by_class,
    )


@torch.inference_mode()
def oracle(dest):
    start = time.perf_counter()
    full, rows = sources.rows()
    dev, extra = [history(k) for k in sources.ARCHIVES]
    original = holdout.reference(full, rows)
    y = original["probabilities"].argmax(-1)
    for key in ("features", "labels", "au"):
        old_key = key if key == "labels" else "original_" + key
        old = np.concatenate([dev[old_key], extra[old_key]])
        if key == "features":
            np.testing.assert_allclose(original[key], old, atol=1e-4, rtol=0)
            original[key] = old  # preserve the two historical reference extractions
        else:
            np.testing.assert_array_equal(original[key], old)
    baseline = np.vstack([dev["original_classes"], extra["original_classes"]])
    np.testing.assert_array_equal(y, baseline)
    choice = np.array([r["choice"]["slot"] for r in rows])
    inputs = [dict(candidates=r["proposals"], box=r["box"], five=r["five"]) for r in rows]
    if any(len(r["candidates"]) != 16 for r in inputs):
        raise ValueError("Different number of candidates")
    print("Scoring all historical PNGs as one read-only diagnostic", len(inputs) * 16, flush=True)
    data, _, gallery = predictions(
        inputs, original, candidates=Path("."), history=direct.ARCHIVE / HISTORY
    )
    data["ref_au"] = original["au"]
    top5 = top_five(
        data["features"].reshape(-1, gallery.shape[1]), np.repeat(original["labels"], 16), gallery
    ).reshape(len(rows), 16)
    for old, ix in ((dev, np.arange(384)), (extra, np.arange(384, 2604))):
        j = old["columns"].tolist().index("Dplus")
        np.testing.assert_array_equal(gallery, old["gallery"])
        for k in ("top1_hit", "pred_cls"):
            np.testing.assert_array_equal(data[k][ix, choice[ix]], old[k][:, j])
        np.testing.assert_array_equal(top5[ix, choice[ix]], old["top5_hit"][:, j])
        selected = data["cosine"][ix, choice[ix]]
        np.testing.assert_array_equal(selected >= TAU, old["cosine"][:, j] >= TAU)
    results = {}
    for cohort, ix, w in (
        ("dev", np.arange(384), dev["weights"]),
        ("complement", np.arange(384, 2604), np.ones(2220)),
        ("full", np.arange(2604), np.ones(2604)),
    ):
        results[cohort] = {str(n): upper(data, ix, y, choice, w, n) for n in (4, 16)}
    write(dest / "upper.json", dict(
        archives=sources.ARCHIVES, classes=list(CLASSES), models=list(MODELS), threshold=TAU,
        code=digest(__file__), seconds=time.perf_counter() - start, results=results,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    ))
    print("Upper bounds", results["full"]["16"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["groups", "oracle"])
    ap.add_argument("run", type=c.name)
    ap.add_argument("--sources", type=c.name, default="dpp_sources")
    args = ap.parse_args()
    torch.set_num_threads(2)
    output = c.local(c.BASE / args.run / "evaluation")
    output.mkdir(exist_ok=False, parents=True)
    if args.mode == "groups":
        teacher_groups(output, args.sources)
    else:
        oracle(output)
