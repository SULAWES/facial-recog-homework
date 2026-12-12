"""Evaluate frozen independent picks from the sealed 384x4 formal prediction archive."""

import csv
import hashlib
from pathlib import Path

import numpy as np
import torch

from facial_recog.preprocessing.face_geometry import MediaPipeFaceLandmarker

from .adaptive import (
    ARCHIVE,
    CLASSES,
    NEUTRAL,
    POOL_SHA,
    REPORT,
    SELECTION,
    STAGES,
    code_hashes,
    evidence,
    scales,
)
from .evaluate import MODELS, TAU, arm, load_identity, per_image_metrics
from .protocol import check, digest, read, write
from .score384 import (
    audit_inputs,
    comparison,
    design,
    expression,
    interval,
    redetection,
    references,
)
from .subset384 import CACHE_SHA, CAND, DETECTOR, SUBSET

OLD = ARCHIVE / "evaluation"
OUT = REPORT / "evaluation"
OLD_SEAL = "8e48610f397d16f9838ab25455920a966a1366d7f0577a6e0c774dad5f23db0c"


def replay():
    frozen = read(REPORT / "frozen.json")
    check(REPORT / "teacher.npz", frozen["teacher"])
    check(REPORT / "selection.json", frozen["selection"])
    check(SELECTION, POOL_SHA)
    if frozen["code"] != code_hashes():
        raise ValueError("Selection code changed")
    rows = read(SELECTION)["items"]
    data = read(REPORT / "selection.json")
    items = data.pop("items")
    with np.load(REPORT / "teacher.npz") as f:
        np.testing.assert_array_equal(f["paths"], [r["input"] for r in rows])
        np.testing.assert_array_equal(f["classes"], CLASSES)
        np.testing.assert_array_equal(f["png_sha256"], [r["png_sha256"] for r in items])
        scale = scales(f["train"])
        probs = f["prob"]
    if (
        data
        != dict(
            split="val",
            pool=POOL_SHA,
            cache=CACHE_SHA,
            classes=list(CLASSES),
            stages=list(STAGES),
            scales=scale.tolist(),
        )
        or len(items) != 384
    ):
        raise ValueError("Selection contract changed")
    for row, item, prob in zip(rows, items, probs, strict=True):
        if evidence(row, prob, scale) != item:
            raise ValueError("Frozen choices or evidence changed")
    return items


def archived_predictions(rows, original, strata, w):
    check(OLD / "completion.json", OLD_SEAL)
    seal = read(OLD / "completion.json")
    paths = [row["input"] for row in rows]
    if (
        seal["selection"] != POOL_SHA
        or seal["threshold"] != TAU
        or seal["samples"] != len(rows)
        or seal["order_sha256"] != hashlib.sha256("\n".join(paths).encode()).hexdigest()
    ):
        raise ValueError("Formal archive does not match draft pool")
    for file in ("predictions.npz", "val_candidates.npz", "results.json"):
        check(OLD / file, seal["sha256"][file])
    with np.load(OLD / "predictions.npz") as p, np.load(OLD / "val_candidates.npz") as q:
        for f in (p, q):
            np.testing.assert_array_equal(f["paths"], paths)
        np.testing.assert_array_equal(p["labels"], original["labels"])
        np.testing.assert_array_equal(p["original_classes"], original["probabilities"].argmax(-1))
        np.testing.assert_array_equal(q["models"], MODELS)
        np.testing.assert_array_equal(q["strata"], strata)
        np.testing.assert_array_equal(q["weights"], w)
        np.testing.assert_array_equal(q["proxy"], [r["proxies"] for r in rows])
        cs = [r["candidates"] for r in rows]
        for key, field in (("png_sha256", "sha256"), ("passed", "passed"), ("valid", "valid")):
            np.testing.assert_array_equal(q[key], [[c[field] for c in rr] for rr in cs])
        if not q["valid"].all() or q["threshold"].item() != TAU:
            raise ValueError("Missing candidate or threshold mismatch")
        for key in ("pred_cls", "top1_hit", "cosine"):
            np.testing.assert_array_equal(q[key], p[key])
        return dict(p)


def effects(metrics, truth, pred):
    """Each vector has its own explicit denominator, shared across all arms."""
    mask = np.ones(len(truth), bool)
    a = truth[:, 0]
    z = pred[:, 0]
    sad = a == CLASSES.index("sad")
    return {
        **{key: (x, mask) for key, x in metrics.items()},
        "nonneutral": (z == a, a != NEUTRAL),
        "neutral": (z == a, a == NEUTRAL),
        "sad": (z == a, sad),
        "sad_to_neutral": (z == NEUTRAL, sad),
        "output_neutral": (z == NEUTRAL, mask),
    }


def summarize(slots, pred, original, w):
    truth = original["probabilities"].argmax(-1)
    labels = original["labels"]
    arms, vectors, paired = {}, {}, {}
    for name, indices in slots.items():
        take = np.arange(len(w)), indices
        z = pred["pred_cls"][take]
        metrics = per_image_metrics(pred, original, take)
        vec = effects(metrics, truth, z)
        vectors[name] = vec
        arms[name] = dict(
            metrics={key: interval(x[m], labels[m], w[m]) for key, (x, m) in vec.items()},
            counts={
                key: dict(n=int(m.sum()), hits=int(x[m].sum()))
                for key, (x, m) in vec.items()
                if x.dtype == bool
            },
            m3={model: expression(truth[:, j], z[:, j], w) for j, model in enumerate(MODELS)},
            slots=indices.tolist(),
        )
    for a, b in (
        ("four", "distance"),
        ("distance", "category"),
        ("category", "adaptive"),
        ("four", "adaptive"),
        ("first", "adaptive"),
    ):
        delta = {}
        for k, (y, m) in vectors[b].items():
            x, mask = vectors[a][k]
            np.testing.assert_array_equal(m, mask)
            d = y[m].astype(float) - x[m]
            delta[k] = dict(
                **interval(d, labels[m], w[m]), higher=int((d > 0).sum()), lower=int((d < 0).sum())
            )
        paired[b + "_minus_" + a] = dict(changed=int((slots[b] != slots[a]).sum()), metrics=delta)
    return arms, paired


@torch.inference_mode()
def main():
    # No evaluation artifacts are consulted before the new choices are verified.
    items = replay()
    data, full, ix, _ = audit_inputs()
    rows = data["items"]
    strata, w = design(read(SUBSET))
    original = references(full, ix, rows)
    pred = archived_predictions(rows, original, strata, w)
    old = read(OLD / "results.json")
    slots = {k: np.array([r["choices"][k]["slot"] for r in rows]) for k in ("first", "four")}
    slots.update({k: np.array([r["slots"][k] for r in items]) for k in STAGES})
    arms, paired = summarize(slots, pred, original, w)
    for name in ("first", "four"):
        base = old["arms"][name]
        np.testing.assert_array_equal(base["slots"], slots[name])
        for k, v in base["metrics"].items():
            np.testing.assert_allclose(arms[name]["metrics"][k]["mean"], v["mean"])
        arms[name]["redetection"] = base["redetection"]
    OUT.mkdir(exist_ok=False)
    for row, item in zip(rows, items, strict=True):
        row["choices"]["adaptive"] = dict(slot=item["slots"]["adaptive"])
    m1 = load_identity()
    with MediaPipeFaceLandmarker(DETECTOR) as detector:
        raw, _ = arm(
            "adaptive",
            rows,
            [full[i] for i in ix],
            pred,
            original,
            m1,
            m1.head.weight.detach().cpu().numpy(),
            detector,
            candidates=CAND,
            output=OUT,
        )
    arms["adaptive"]["redetection"] = redetection(raw["redetection"], w)
    write(OUT / "redetection.json", raw["redetection"])
    comparison(
        [rows[i] for i in np.linspace(0, 383, 10, dtype=int)], output=OUT, extra=("adaptive",)
    )
    summary = []
    for name, rec in arms.items():
        summary.append(
            dict(
                arm=name,
                **{k: v["mean"] for k, v in rec["metrics"].items()},
                macro=rec["m3"]["scratch"]["macro_ecr"],
                realigned_tar=rec.get("redetection", {}).get("tar_detected"),
            )
        )
    with (OUT / "weighted.csv").open("x") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    write(
        OUT / "results.json",
        dict(
            arms=arms,
            paired=paired,
            classes=CLASSES,
            identities=len(np.unique(original["labels"])),
            samples=len(rows),
            threshold=TAU,
        ),
    )
    write(
        OUT / "completion.json",
        dict(
            frozen=digest(REPORT / "frozen.json"),
            original=OLD_SEAL,
            code=digest(Path(__file__)),
            sha256={
                str(f.relative_to(OUT)): digest(f)
                for f in OUT.rglob("*")
                if f.is_file() and not f.is_symlink()
            },
        ),
    )
    print((OUT / "weighted.csv").read_text())


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
