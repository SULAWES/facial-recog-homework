"""Frozen C+ vs direct composite. Score only after all B files have been sealed."""

import csv
import time
from pathlib import Path

import numpy as np
import torch

from facial_recog.evaluation.privacy import closed_set_topk, l2_normalize
from facial_recog.preprocessing.face_geometry import MediaPipeFaceLandmarker

from . import direct384 as direct
from .evaluate import CLASSES, HISTORY, MODELS, TAU, arm, per_image_metrics, predictions
from .motion_metrics import Paired, estimate, transitions
from .protocol import FIXED, check, digest, read, write
from .score384 import design, references
from .subset384 import DETECTOR, SUBSET

OUT = direct.REPORT / "evaluation"
PAST = direct.CP / "evaluation"
LOCK = "daaa99cdbca629b0269a8b5c392166899261d29ea17ce7ce90986ef936c9bbf9"
M3_LOCK = "8d4c10d5db8997fc29908f41858fce045c792956f1872064ec0e0621c2ff810f"
IDX = np.arange(384)
NEUTRAL = CLASSES.index("neutral")


def sealed():
    seal = read(direct.REPORT / "frozen.json")
    if set(seal) != {"plan.json", "selection.json", "check10.json"}:
        raise ValueError("Incomplete seal")
    for name, sha in {**seal, **read(direct.REPORT / "check10.json")}.items():
        check(direct.REPORT / name, sha)
    if read(direct.REPORT / "plan.json") != direct.protocol():
        raise ValueError("Generation drift")
    full, ix, rows = direct.inputs()
    items = read(direct.REPORT / "selection.json")["items"]
    direct.validate(rows, items)
    if items[:10] != read(direct.REPORT / "ten.json")["items"]:
        raise ValueError("Smoke rows changed")
    check(direct.ARCHIVE / HISTORY / "completion.json", M3_LOCK)
    check(DETECTOR, FIXED[Path(DETECTOR)])
    check(PAST / "completion.json", LOCK)
    archive = read(PAST / "completion.json")
    if archive["frozen"] != direct.SEAL:
        raise ValueError("C+ archive mismatch")
    for name in ("predictions.npz", "Cplus/redetection.json", "results.json"):
        check(PAST / name, archive["sha256"][name])
    original = references(
        full, ix, rows, history=direct.ARCHIVE / HISTORY, subset=direct.ARCHIVE / SUBSET
    )
    strata, w = design(read(direct.ARCHIVE / SUBSET))
    with np.load(PAST / "predictions.npz") as f:
        p = dict(f)
    for k, expected in dict(
        paths=[r["input"] for r in rows],
        labels=original["labels"],
        original_classes=original["probabilities"].argmax(-1),
        models=MODELS,
        weights=w,
        strata=strata,
        threshold=TAU,
        Cplus=[0 if r["A"]["fallback"] else 2 for r in rows],
    ).items():
        np.testing.assert_array_equal(p[k], expected)
    a = IDX, p["Cplus"]
    np.testing.assert_array_equal(p["png_sha256"][a], [r["A"]["sha256"] for r in rows])
    return [full[i] for i in ix], rows, items, p, a, original


def top_five(probes, labels, gallery):
    sim = l2_normalize(probes) @ l2_normalize(gallery).T
    top = np.argpartition(-sim, 4, axis=1)[:, :5]
    correct = (top == labels[:, None]).any(1)
    check_top = closed_set_topk(probes, labels, gallery, np.arange(len(gallery)))
    np.testing.assert_allclose(correct.mean(), check_top["top5"])
    return correct


def metrics(pred, original, j, det, boot):
    take = IDX, j
    y = original["probabilities"].argmax(-1)
    z = pred["pred_cls"][take]
    vals = per_image_metrics(pred, original, take)
    stats = {k: boot.ratio(vals[k]) for k in ("top1", "tar", "mean_ecr", "pyfeat_au")}
    stats["top5"] = boot.ratio(pred["top5_hit"][take])
    for col, model in enumerate(MODELS):
        stats[model] = boot.ratio(z[:, col] == y[:, col])
    stats["nonneutral"] = boot.ratio(vals["scratch"], y[:, 0] != NEUTRAL)
    for k, c in enumerate(CLASSES):
        stats[c] = boot.ratio(vals["scratch"], y[:, 0] == k)
    stats["scratch_macro"] = np.mean([stats[c] for c in CLASSES], axis=0)
    detect = np.zeros(len(y), bool)
    verified = detect.copy()
    detect[det["indices"]] = True
    verified[det["indices"]] = np.array(det["cosine"]) >= TAU
    if det["attempted"] != len(y) or detect.sum() != det["detected"]:
        raise ValueError("Mismatched detector denominator")
    stats["detected"] = boot.ratio(detect)
    stats["realigned_tar"] = boot.ratio(verified, detect)
    return stats


def changes(truth, predicted):
    groups = dict(all=np.ones(len(truth), bool), nonneutral=truth != NEUTRAL)
    groups.update({c: truth == k for k, c in enumerate(CLASSES)})
    counts = {}
    for name, mask in groups.items():
        d = transitions(truth, predicted[:, 0], predicted[:, 1], mask)
        counts[name] = dict(**d, net=d["rescued"] - d["lost"])
    return counts


@torch.inference_mode()
def main():
    start = time.perf_counter()
    records, rows, items, prior, a, orig = sealed()
    views = [
        dict(
            input=r["input"],
            box=r["box"],
            five=r["five"],
            candidates=[t["B"]],
            choices={"B": {"slot": 0}},
        )
        for r, t in zip(rows, items, strict=True)
    ]
    print("Verified C+ and B seals. Scoring only the 384 B PNGs.", flush=True)
    out, m1, gallery = predictions(
        views, orig, candidates=Path("."), history=direct.ARCHIVE / HISTORY
    )
    pred = {k: np.stack([prior[k][a], v[:, 0]], axis=1) for k, v in out.items()}
    pred["top5_hit"] = np.stack(
        [top_five(pred["features"][:, j], orig["labels"], gallery) for j in range(2)], axis=1
    )
    if (pred["top1_hit"] & ~pred["top5_hit"]).any():
        raise ValueError("Top-1 outside Top-5")
    OUT.mkdir(exist_ok=False)
    det_a = read(PAST / "Cplus/redetection.json")
    with MediaPipeFaceLandmarker(DETECTOR) as detector:
        b, _ = arm(
            "B", views, records, out, orig, m1, gallery, detector, candidates=Path("."), output=OUT
        )
    det_b = b["redetection"]
    write(OUT / "B/redetection.json", det_b)
    write(OUT / "A_redetection.json", det_a)
    cols = ("A", "B")
    data = {
        k: prior[k]
        for k in ("paths", "models", "original_classes", "weights", "labels", "strata", "threshold")
    }
    png_sha = [[r[k]["sha256"] for k in cols] for r in items]
    np.savez_compressed(
        OUT / "predictions.npz",
        **data,
        **pred,
        columns=cols,
        png_sha256=png_sha,
        gallery=gallery,
        original_au=orig["au"],
        original_features=orig["features"],
    )
    boot = Paired(data["labels"], data["weights"])
    stats = [metrics(pred, orig, j, d, boot) for j, d in enumerate((det_a, det_b))]
    previous = read(PAST / "results.json")["arms"]["Cplus"]["metrics"]
    report = {}
    for key, value in stats[0].items():
        if key != "top5":
            np.testing.assert_allclose(value[0], previous[key]["mean"], rtol=0, atol=1e-10)
        other = stats[1][key]
        report[key] = dict(A=estimate(value), B=estimate(other), delta=estimate(other - value))
    counts = changes(data["original_classes"][:, 0], pred["pred_cls"][:, :, 0])
    elapsed = np.array([r["seconds"] for r in items])
    timing = dict(
        seconds=elapsed.sum(),
        mean_ms=1000 * elapsed.mean(),
        p50_ms=np.median(elapsed) * 1000,
        p95_ms=np.percentile(elapsed, 95) * 1000,
        eval_seconds=time.perf_counter() - start,
    )
    result = dict(
        metrics=report,
        transitions=counts,
        timing=timing,
        n=len(items),
        identities=boot.n,
        threshold=TAU,
        top1_under_10=bool(stats[1]["top1"][0] < 0.1),
        detected=[d["detected"] for d in (det_a, det_b)],
    )
    write(OUT / "results.json", result)
    with (OUT / "paired.csv").open("x") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "A", "B", "B-A", "lower", "upper", "valid_draws"])
        for k, v in report.items():
            d = v["delta"]
            writer.writerow(
                [k, v["A"]["mean"], v["B"]["mean"], d["mean"], *d["ci95"], d["valid_draws"]]
            )
    write(
        OUT / "completion.json",
        dict(
            cplus=LOCK,
            frozen=digest(direct.REPORT / "frozen.json"),
            code=digest(__file__),
            sha256={
                str(p.relative_to(OUT)): digest(p)
                for p in OUT.rglob("*")
                if p.is_file() and not p.is_symlink()
            },
        ),
    )
    print((OUT / "paired.csv").read_text(), counts, timing, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
