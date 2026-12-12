"""Offline only. Score fixed-person edits after the Val selection has been sealed."""

import csv
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from facial_recog.preprocessing.face_geometry import MediaPipeFaceLandmarker

from .evaluate import CLASSES, MODELS, TAU, arm, per_image_metrics, predictions
from .motion384 import NEW, PLAN, REPORT, TEN, check_ten, load_plan, validate
from .motion_metrics import Paired, decision_slots, estimate, transitions
from .protocol import check, digest, read, write
from .score384 import audit_inputs, design, expression, redetection, references
from .score_adaptive384 import OLD_SEAL, archived_predictions
from .subset384 import CAND, DETECTOR, SUBSET

OUT = REPORT / "evaluation"
N = 384
INDEX = np.arange(N)
NEUTRAL = list(CLASSES).index("neutral")


def sealed():
    seal = read(REPORT / "frozen.json")
    if set(seal) != {"selection.json", "plan.json", "check10.json", "train.npz"}:
        raise ValueError("Incomplete seal")
    for path, sha in seal.items():
        check(REPORT / path, sha)
    check_ten()
    doc = read(REPORT / "selection.json")
    if doc["split"] != "val" or doc["arms"] != list("ABC") or len(doc["items"]) != N:
        raise ValueError("Incomplete Val coverage")
    data, full, ix, _ = audit_inputs()
    rows = data["items"]
    pars = load_plan(rows)
    for i, (row, r) in enumerate(zip(rows, doc["items"], strict=True)):
        validate(row, r, pars)
        if (i in TEN) != r["replay"]:
            raise ValueError("Replay mismatch")
    return doc, rows, full, ix


def baseline(rows, records, original, w, strata):
    old = archived_predictions(rows, original, strata, w)
    index = INDEX, np.array([r["slot"] for r in records])
    x = per_image_metrics(old, original, index)
    y = original["probabilities"].argmax(-1)[:, 0]
    z = old["pred_cls"][index][:, 0]
    active = y != NEUTRAL
    check_values = np.array(
        [
            np.average(x["top1"], weights=w),
            np.average(y == z, weights=w),
            expression(y, z, w)["macro_ecr"],
            np.average(y[active] == z[active], weights=w[active]),
        ]
    )
    print("A: Top-1 / ECR / Macro / non-neutral", 100 * check_values, flush=True)
    np.testing.assert_allclose(check_values * 100, [1.57, 57.12, 35.85, 52.36], atol=0.0051, rtol=0)
    missing = ~(old["pred_cls"][:, :, 0] == y[:, None]).any(1)
    if missing.sum() != 104:
        raise ValueError("Unexpected historical coverage")
    return old, index, missing


def image_rows(rows, items):
    slots = {"A": np.zeros(N, int)}
    for j, k in enumerate("BC", 1):
        slots[k + "_screen"], slots[k] = decision_slots(items, k, j)
    raw, views = [], []
    for i, (row, r) in enumerate(zip(rows, items, strict=True)):
        geom = dict(input=row["input"], box=row["box"], five=row["five"])
        a = row["candidates"][r["slot"]]
        edits = [r["B"], r["C"]]
        raw.append(dict(**geom, candidates=edits))
        candidates = [dict(a, png=str(CAND / a["png"]))]
        for c in edits:
            candidates.append(dict(c, png=str(NEW / c["png"])) if "png" in c else {})
        choices = {name: dict(slot=int(v[i])) for name, v in slots.items()}
        for name in "BC":
            if candidates[choices[name]["slot"]]["sha256"] != r[name]["final_sha256"]:
                raise ValueError("Output hash and fallback disagree")
        views.append(dict(**geom, candidates=candidates, choices=choices))
    return slots, raw, views


def vectors(pred, original, take, boot, aux, det):
    y = original["probabilities"].argmax(-1)
    z = pred["pred_cls"][take]
    m = {k: boot.ratio(v) for k, v in per_image_metrics(pred, original, take).items()}
    m["nonneutral"] = boot.ratio(z[:, 0] == y[:, 0], y[:, 0] != NEUTRAL)
    for j, model in enumerate(MODELS):
        same = y[:, j] == z[:, j]
        m[model] = boot.ratio(same)
        classes = [boot.ratio(same, y[:, j] == k) for k in range(7)]
        m[model + "_macro"] = np.mean(classes, axis=0)
        if j == 0:
            m.update(zip(CLASSES, classes, strict=True))
    detected = np.zeros(N, bool)
    hit = np.zeros(N, bool)
    detected[det["indices"]] = True
    hit[det["indices"]] = np.asarray(det["cosine"]) >= TAU
    m.update(
        detected=boot.ratio(detected),
        realigned_tar=boot.ratio(hit, detected),
        verified_over_all=boot.ratio(hit),
        libreface=boot.ratio(aux[take][:, 1]),
        js=boot.ratio(aux[take][:, 0]),
    )
    return m


def diagnose(items, slots, targets, z, missing, w):
    a = z[:, 0]
    result = {}
    groups = {
        "all": np.ones(N, bool),
        "missing104": missing,
        "nonneutral": targets != NEUTRAL,
        **{c: targets == i for i, c in enumerate(CLASSES)},
    }
    for key in "BC":
        passed = slots[key + "_screen"] != 0
        accepted = slots[key] != 0
        screen = z[INDEX, slots[key + "_screen"]]
        actual = z[INDEX, slots[key]]
        rejected = passed & ~accepted
        part = {}
        for label, mask in groups.items():
            part[label] = dict(
                final=transitions(targets, a, actual, mask),
                before_gate=transitions(targets, a, screen, mask),
                rejected=transitions(targets, a, screen, mask & rejected),
            )
        result[key] = dict(
            accepted=int(accepted.sum()),
            fallback=int((~accepted).sum()),
            weighted_accepted=float(np.average(accepted, weights=w)),
            reasons=dict(Counter(r[key]["reason"] for r in items)),
            screen_pass=int(passed.sum()),
            groups=part,
        )
    return result


def eligible_stats(pred, original, take, mask, w):
    vals = per_image_metrics(pred, original, take)
    y = original["probabilities"].argmax(-1)
    z = pred["pred_cls"][take]

    def rate(x, m):
        return float(np.average(x[m], weights=w[m])) if m.any() else None

    stats = {name: rate(v, mask) for name, v in vals.items()}
    stats["nonneutral"] = rate(vals["scratch"], mask & (y[:, 0] != NEUTRAL))
    for j, name in enumerate(MODELS):
        stats[name] = rate(z[:, j] == y[:, j], mask)
    return stats


@torch.inference_mode()
def main():
    start = time.time()
    doc, rows, full, ix = sealed()
    items = doc["items"]
    original = references(full, ix, rows)
    strata, w = design(read(SUBSET))
    old, index, missing = baseline(rows, items, original, w, strata)
    slots, raw, views = image_rows(rows, items)
    OUT.mkdir(exist_ok=False)
    torch.cuda.reset_peak_memory_stats()
    new, m1, gallery = predictions(raw, original, candidates=NEW)
    pred = {k: np.concatenate((old[k][index][:, None], v), axis=1) for k, v in new.items()}
    labels = original["labels"]
    truth = original["probabilities"].argmax(-1)
    valid = np.array([[bool(c.get("png")) for c in row["candidates"]] for row in views])
    sha = np.array([[c.get("sha256", "") for c in row["candidates"]] for row in views])
    np.savez_compressed(
        OUT / "predictions.npz",
        **pred,
        paths=[row["input"] for row in views],
        labels=labels,
        original_classes=truth,
        weights=w,
        strata=strata,
        columns=["A", "B_raw", "C_raw"],
        png_sha256=sha,
        has_png=valid,
        threshold=TAU,
        models=MODELS,
        **slots,
    )
    # Only valid, screened rows can enter an endpoint, so absent values are never selected.
    aux = np.array([[c.get("errors", [np.nan] * 3) for c in row["candidates"]] for row in views])
    diag = diagnose(items, slots, truth[:, 0], pred["pred_cls"][:, :, 0], missing, w)
    for key in "BC":
        passed = slots[key + "_screen"] != 0
        diag[key]["eligible_only"] = {
            name: eligible_stats(pred, original, (INDEX, slots[name]), passed, w)
            for name in ("A", key + "_screen", key)
        }
    boot = Paired(labels, w)
    stats, estimates = {}, {}
    records = [full[i] for i in ix]
    with MediaPipeFaceLandmarker(DETECTOR) as detector:
        for name, nn in slots.items():
            take = INDEX, nn
            if not valid[take].all():
                raise ValueError("Chosen PNG is missing")
            rec, _ = arm(
                name,
                views,
                records,
                pred,
                original,
                m1,
                gallery,
                detector,
                candidates=Path("."),
                output=OUT,
            )
            det = rec["redetection"]
            aligned = redetection(det, w)
            write(OUT / name / "redetection.json", det)
            values = vectors(pred, original, take, boot, aux, det)
            estimates[name] = values
            metrics = {k: estimate(v) for k, v in values.items()}
            if aligned["tar_detected"] is not None:
                np.testing.assert_allclose(
                    metrics["realigned_tar"]["mean"], aligned["tar_detected"]
                )
            z = pred["pred_cls"][take]
            stats[name] = dict(
                metrics=metrics,
                attempts=len(items),
                detected=det["detected"],
                top1_under_10=bool(metrics["top1"]["mean"] < 0.1),
                m3={m: expression(truth[:, j], z[:, j], w) for j, m in enumerate(MODELS)},
            )
            print(name, det["detected"], metrics["scratch"], flush=True)
    pairs = {}
    for name, v in estimates.items():
        if name != "A":
            pairs[name + "_minus_A"] = {k: estimate(x - estimates["A"][k]) for k, x in v.items()}
    workers = doc["workers"]
    timing = dict(
        workers=workers,
        prepare=read(PLAN)["seconds"],
        prepare_mib=read(PLAN)["peak_mib"],
        ten=workers[0]["end"] - workers[0]["start"],
        remaining=max(v["end"] for v in workers[1:]) - min(v["start"] for v in workers[1:]),
        mean_seconds=float(np.mean([r["seconds"] for r in items])),
        renders=sum(r["renders"] for r in items),
        failed_pairs=sum(len(r["probe"]["failures"]) for r in items),
        evaluation=time.time() - start,
        eval_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    write(
        OUT / "results.json",
        dict(
            arms=stats,
            paired=pairs,
            diagnosis=diag,
            timing=timing,
            threshold=TAU,
            classes=CLASSES,
            samples=N,
            identities=len(np.unique(labels)),
            missing=int(missing.sum()),
        ),
    )
    with (OUT / "weighted.csv").open("x") as f:
        writer = csv.DictWriter(f, fieldnames=["arm", *estimates["A"]])
        writer.writeheader()
        for name, entry in stats.items():
            writer.writerow(dict(arm=name, **{k: v["mean"] for k, v in entry["metrics"].items()}))
    with (OUT / "paired.csv").open("x") as f:
        writer = csv.writer(f)
        writer.writerow(["pair", "metric", "delta", "lower", "upper", "valid_draws"])
        for pair, metrics in pairs.items():
            for k, v in metrics.items():
                writer.writerow(
                    [pair, k, v["mean"], *(v["ci95"] or (None, None)), v["valid_draws"]]
                )
    write(
        OUT / "completion.json",
        dict(
            frozen=digest(REPORT / "frozen.json"),
            archive=OLD_SEAL,
            code={f.name: digest(f) for f in Path(__file__).parent.glob("*.py")},
            sha256={
                str(f.relative_to(OUT)): digest(f)
                for f in OUT.rglob("*")
                if f.is_file() and not f.is_symlink()
            },
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
