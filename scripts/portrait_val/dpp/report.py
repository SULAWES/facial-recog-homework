"""Post-seal metrics and independent recount. No feedback to generation."""

import csv
from itertools import combinations

import numpy as np

from ..anon import census_check, holdout, recount
from ..anon import contract as c
from ..evaluate import CLASSES, MODELS, TAU
from ..motion_metrics import Paired, estimate, transitions
from ..protocol import check, digest, read, write
from . import diagnose

HARD = ("angry", "disgust", "fear", "surprise")
CONSTANTS = ("threshold", "columns", "models", "gallery")
FIXED = ("paths", "labels", "original_classes", "original_au", "original_features", "weights")
OUT = ("cosine", "features", "top1_hit", "top5_hit", "pred_cls", "au", "png_sha256", *MODELS)


def verify(data, detections):
    n, m = len(data["paths"]), len(data["columns"])
    if (
        len(set(data["paths"])) != n or len(set(data["columns"])) != m
        or len(detections) != m or float(data["threshold"]) != TAU
        or tuple(data["models"]) != tuple(MODELS)
        or any(v.shape[:2] != (n, m) for v in (data[k] for k in OUT))
        or any(len(data[k]) != n for k in FIXED)
        or data["columns"][0] != "Dplus"
    ):
        raise ValueError("Incorrect evaluation panel")
    if any(not np.isfinite(data[k]).all() for k in (*MODELS, "cosine", "features", "au")):
        raise ValueError("Nonfinite evaluation outputs")
    np.testing.assert_array_equal(data["pred_cls"], np.stack(
        [data[name].argmax(-1) for name in MODELS], axis=2
    ))
    if (data["top1_hit"] & ~data["top5_hit"]).any():
        raise ValueError("Top-1 outside Top-5")
    return holdout.pack(data, detections)


def hard_classes(panel, names):
    y = panel["original_classes"][:, 0]
    pred = panel["pred_cls"][:, :, 0]
    tough = np.isin(y, [CLASSES.index(key) for key in HARD])
    boot = Paired(panel["labels"], panel["weights"])
    values = {}
    for j, name in enumerate(names):
        keep = y == pred[:, j]
        secure = ~panel["top1_hit"][:, j] & (panel["cosine"][:, j] < TAU)
        values[name] = dict(
            hard_ecr=boot.ratio(keep, tough),
            hard_macro=np.mean([boot.ratio(keep, y == CLASSES.index(k)) for k in HARD], 0),
            hard_joint=boot.ratio(keep & secure, tough),
            other_ecr=boot.ratio(keep, ~tough),
        )
    pairs = {}
    for i, j in combinations(range(len(names)), 2):
        key = f"{names[j]}-{names[i]}"
        values[key] = {k: values[names[j]][k] - values[names[i]][k] for k in values[names[i]]}
        pairs[key] = transitions(y, pred[:, i], pred[:, j], tough)
    return dict(
        classes=list(HARD), n=int(tough.sum()), changes=pairs,
        estimates={k: {v: estimate(z) for v, z in d.items()} for k, d in values.items()},
    )


def goals(d, names):
    boot = Paired(d["labels"], d["weights"])
    out = {}
    for j, key in enumerate(names):
        vals = holdout.one_arm(d, j, boot)
        out[key] = census_check.goals(vals)
    return out


def merge(dev, extra, full):
    """Concatenate once in dev-plus-complement order, then independently sort by full index."""
    a, da = dev
    b, db = extra
    for k in CONSTANTS:
        np.testing.assert_array_equal(a[k], b[k])
    data = {k: a[k] for k in CONSTANTS}
    data.update({k: np.concatenate([a[k], b[k]]) for k in (*FIXED, *OUT, "full_index")})
    data["weights"] = np.ones(len(data["paths"]))
    ids = data["full_index"]
    np.testing.assert_array_equal(np.sort(ids), np.arange(2604))
    np.testing.assert_array_equal(data["paths"][np.argsort(ids)], [r.path for r in full])
    np.testing.assert_array_equal(data["labels"][np.argsort(ids)], [r.label for r in full])
    detections = []
    offset = len(a["paths"])
    for x, y in zip(da, db, strict=True):
        detections.append(dict(
            attempted=len(ids), detected=x["detected"] + y["detected"],
            indices=x["indices"] + [i + offset for i in y["indices"]],
            cosine=x["cosine"] + y["cosine"], failures=x["failures"] + y["failures"],
        ))
    unsorted = verify(data, detections)
    panel = holdout.census(verify(a, da), verify(b, db), a["full_index"], b["full_index"])
    for k in panel:
        np.testing.assert_array_equal(panel[k], unsorted[k][np.argsort(ids)])
    return data, detections, panel


def summarize(data, detections, ref, cohort, panel=None, source="dpp_sources"):
    names = data["columns"].tolist()
    if panel is None:
        panel = verify(data, detections)
        ix = data["full_index"]
    else:
        ix = np.arange(len(panel["paths"]))
    aux = diagnose.source_info(source, ix)
    report = holdout.summarize(panel, names)
    report.update(
        cohort=cohort, sources=digest(c.BASE / source / "complete.json"),
        basic=goals(panel, names), hard=hard_classes(panel, names),
        teachers={key: diagnose.compare(panel, aux, 0, j) for j, key in enumerate(names) if j},
        repeated_png=holdout.identical_outputs(data, verify(data, detections)),
    )
    for k, vals in ref["metrics"].items():
        if report["metrics"][k]["Dplus"] != vals["Dplus"]:
            raise ValueError(f"D+ metric or paired interval changed for {k}")
    if (report["scratch_matrix"]["Dplus"] != ref["scratch_matrix"]["Dplus"]
            or ref["threshold"] != TAU):
        raise ValueError("D+ confusion matrix or threshold drift")
    report["recount"] = recount.verify(data, detections, report)
    return report


def verified(name):
    dest = c.local(c.BASE / c.name(name) / "evaluation")
    stamp = read(dest / "completion.json")
    check(dest.parent / "frozen.json", stamp["frozen"])
    for path, sha in stamp["sha256"].items():
        check(dest / path, sha)
    for key, sha in read(dest.parent / "frozen.json")["runs"].items():
        check(c.local(c.BASE / c.name(key) / "frozen.json"), sha)
    with np.load(dest / "predictions.npz", allow_pickle=False) as archive:
        data = dict(archive)
    det = [read(dest / k / "redetection.json") for k in data["columns"]]
    verify(data, det)
    return data, det


def tables(dest, report):
    dest.mkdir(exist_ok=True)
    write(dest / "results.json", report)
    names = report["columns"]
    metrics = dict(report["metrics"], joint=report["diagnostics"]["private_and_retained"])
    for k in ("hard_ecr", "hard_macro", "hard_joint"):
        metrics[k] = {v: d[k] for v, d in report["hard"]["estimates"].items()}
    with (dest / "paired.csv").open("x") as f:
        w = csv.writer(f)
        w.writerow(["metric", "arm_or_change", "mean", "ci_low", "ci_high", "valid_draws"])
        for k, values in metrics.items():
            for column, r in values.items():
                w.writerow([k, column, r["mean"], *(r["ci95"] or ["", ""]), r["valid_draws"]])
    with (dest / "summary.csv").open("x") as f:
        w = csv.writer(f)
        w.writerow(["arm", *metrics, "basic_goals"])
        for name in names:
            w.writerow([name, *(v[name]["mean"] for v in metrics.values()),
                        report["basic"][name]["point"]])
    with (dest / "confusion.csv").open("x") as f:
        w = csv.writer(f)
        w.writerow(["arm", "source", *CLASSES])
        for name in names:
            for key, row in zip(CLASSES, report["scratch_matrix"][name], strict=True):
                w.writerow([name, key, *row])
    print(report["cohort"], report["n"], report["identities"], report["recount"])
    for key in names:
        values = ["top1", "tar", "scratch", "scratch_macro", "nonneutral", "mean_ecr", "joint"]
        print(key, {k: round(100 * metrics[k][key]["mean"], 3) for k in values})
