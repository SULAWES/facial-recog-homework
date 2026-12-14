"""Offline evaluation of a precommitted D+ recipe on the 2,220 remaining Val images.

Report the disjoint image complement and the exploratory full Val census separately.
No code here is part of the production selector.
"""

import argparse
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from facial_recog.evaluation.privacy import paired_cosine
from facial_recog.preprocessing.face_geometry import MediaPipeFaceLandmarker

from .. import direct384 as direct
from .. import score_direct384 as past
from ..evaluate import CLASSES, HISTORY, MODELS, TAU, arm, predictions
from ..motion_metrics import Paired, estimate
from ..protocol import FIXED, check, digest, read, write
from ..subset384 import DETECTOR
from . import contract as c
from . import evidence, four, plus, score

REFERENCE = direct.ARCHIVE / "outputs/reports/val/geoanon_v1/full"
REFERENCE_SEAL = "f8d4b9f7201499c98898f8a29fd89ad5a994e4acc9095fb94308bccd83a20063"
FEATURES = "3517b2ca78520fe44889662a5892f961e39484b197b81a617660b633eb179efb"


def reference(full, items):
    """Only use original-image vectors, probabilities and AU from the frozen Val archives."""
    history = direct.ARCHIVE / HISTORY
    check(history / "completion.json", past.M3_LOCK)
    product = "predictions/pins_val.npz"
    check(history / product, read(history / "completion.json")["product_sha256"][product])
    check(REFERENCE / "completion.json", REFERENCE_SEAL)
    check(REFERENCE / "joint.npz", FEATURES)
    meta = read(REFERENCE / "completion.json")
    if meta["threshold"] != TAU or meta["samples"] != len(full):
        raise ValueError("Val reference drift")
    ids = [t["full_index"] for t in items]
    with np.load(history / product) as m3, np.load(REFERENCE / "joint.npz") as m1:
        for archive in (m3, m1):
            np.testing.assert_array_equal(archive["paths"], [r.path for r in full])
            np.testing.assert_array_equal(archive["labels"], [r.label for r in full])
        np.testing.assert_array_equal(m3["boxes"][ids], [r["box"] for r in items])
        return dict(
            features=m1["original_features"][ids],
            labels=m1["labels"][ids],
            probabilities=np.stack([m3[n + "_fer"][ids] for n in MODELS], axis=1),
            au=m3["pyfeat_au"][ids],
        )


def reopen(run, prior):
    """Validate all released PNGs, the proposal trace, and the complement before scoring."""
    root = c.local(c.BASE / run)
    full, subset, rows = direct.inputs()
    left = plus.remaining_rows(full, subset)
    parent = c.local(c.BASE / prior)
    base, _ = c.sealed(prior, rows)
    check(DETECTOR, FIXED[Path(DETECTOR)])
    seal = read(root / "frozen.json")
    if set(seal) != {"plan.json", "smoke.json", "selection.json"}:
        raise ValueError("Bad held-out seal")
    for file, sha in seal.items():
        check(root / file, sha)
    plan = read(root / "plan.json")
    if (
        base["arms"] != plus.DEV
        or plan["split"] != "val"
        or plan["prior"] != digest(parent / "frozen.json")
        or plan["recipe"] != base["recipe"]
        or plan["arms"] != plus.REMAINING
        or plan["n"] != len(left)
        or plan["order"] != [[r["input"], r["full_index"]] for r in left]
    ):
        raise ValueError("Recipe or population mismatch")
    items = read(root / "selection.json")["items"]
    smoke = read(root / "smoke.json")
    if smoke["plan"] != seal["plan.json"] or [items[j] for j in plan["smoke"]] != smoke["items"]:
        raise ValueError("Inspection rows changed")
    for i, (r, t) in enumerate(zip(left, items, strict=True)):
        folder = c.local(c.IMAGES / run / f"{i:04}")
        fields = ("input", "full_index", "box", "five", "source_geometry_digest")
        if (
            t["input"] != r["input"]
            or t["full_index"] != r["full_index"]
            or plus.verify_row(folder, {k: t[k] for k in fields}, i, seal["plan.json"]) != t
            or t["First0"]["png"] != str(folder / "disabled.png")
        ):
            raise ValueError(f"Invalid held-out output {i}")
    return full, subset, items


def alignments(n, det):
    detect = np.zeros(n, bool)
    cosine = np.zeros(n, float)
    ix = np.asarray(det["indices"], int)
    vals = np.asarray(det["cosine"], float)
    if (
        det["attempted"] != n
        or det["detected"] != len(ix)
        or len(ix) + len(det["failures"]) != n
        or len(np.unique(ix)) != len(ix)
        or (ix < 0).any()
        or (ix >= n).any()
        or ix.shape != vals.shape
        or not np.isfinite(vals).all()
    ):
        raise ValueError("Detector denominator or pairing changed")
    detect[ix] = True
    cosine[ix] = vals
    return detect, cosine


def pack(data, det):
    """Common array representation for weighted audit and unweighted confirmation."""
    out = {
        k: data[k]
        for k in (
            "paths",
            "labels",
            "weights",
            "original_classes",
            "original_au",
            "pred_cls",
            "cosine",
            "top1_hit",
            "top5_hit",
            "au",
        )
    }
    aligned = [alignments(len(out["labels"]), row) for row in det]
    out["detected"], out["realigned"] = (np.stack(v, axis=1) for v in zip(*aligned, strict=True))
    return out


def one_arm(d, j, boot):
    y = d["original_classes"]
    z = d["pred_cls"][:, j]
    main = y[:, 0]
    match = y == z
    fixed = d["cosine"][:, j]
    detected = d["detected"][:, j]
    agreement = boot.ratio(match.mean(-1))
    pyfeat = boot.ratio(np.abs(d["au"][:, j] - d["original_au"]).mean(-1))
    points = dict(
        top1=boot.ratio(d["top1_hit"][:, j]),
        tar=boot.ratio(fixed >= TAU),
        mean_ecr=agreement,
        pyfeat_au=pyfeat,
        top5=boot.ratio(d["top5_hit"][:, j]),
    )
    for k, name in enumerate(MODELS):
        points[name] = boot.ratio(match[:, k])
    points["nonneutral"] = boot.ratio(match[:, 0], main != CLASSES.index("neutral"))
    for k, name in enumerate(CLASSES):
        points[name] = boot.ratio(match[:, 0], main == k)
    points.update(
        scratch_macro=np.mean([points[k] for k in CLASSES], axis=0),
        detected=boot.ratio(detected),
        realigned_tar=boot.ratio(d["realigned"][:, j] >= TAU, detected),
        cosine=boot.ratio(fixed),
    )
    return points


def summarize(d, names):
    boot = Paired(d["labels"], d["weights"])
    y = d["original_classes"][:, 0]
    pred = d["pred_cls"][:, :, 0]
    if len(set(names)) != len(names) or pred.shape != (len(y), len(names)):
        raise ValueError("Column drift")
    per = [one_arm(d, j, boot) for j in range(len(names))]
    metrics = {}
    for metric in per[0]:
        draws = {name: v[metric] for name, v in zip(names, per, strict=True)}
        for a, b in combinations(names, 2):
            draws[f"{b}-{a}"] = draws[b] - draws[a]
        metrics[metric] = {k: estimate(v) for k, v in draws.items()}
    transitions = {
        f"{names[j]}-{names[i]}": past.changes(y, pred[:, [i, j]])
        for i, j in combinations(range(len(names)), 2)
    }
    confusions = {}
    for j, key in enumerate(names):
        matrix = np.zeros((len(CLASSES), len(CLASSES)))
        np.add.at(matrix, (y, pred[:, j]), boot.w)
        confusions[key] = matrix.tolist()
    result = dict(
        columns=names,
        classes=list(CLASSES),
        models=list(MODELS),
        metrics=metrics,
        scratch_matrix=confusions,
        transitions=transitions,
        n=len(y),
        threshold=TAU,
        identities=boot.n,
        detected=d["detected"].sum(0).tolist(),
    )
    result["diagnostics"] = evidence.outcomes(d, result)
    return result


def single(d, j):
    keep = {"paths", "labels", "weights", "original_classes", "original_au"}
    return {k: v if k in keep else v[:, j : j + 1] for k, v in d.items()}


def census(dev, extra, ix, more):
    """Remove design weights. A census has exactly one observation per Val image."""
    indices = np.asarray([*ix, *more])
    np.testing.assert_array_equal(np.sort(indices), np.arange(2604))
    order = np.argsort(indices)
    merged = {k: np.concatenate([dev[k], extra[k]], axis=0)[order] for k in dev}
    if len(set(merged["paths"])) != 2604:
        raise ValueError("Duplicate image in Val census")
    merged["weights"] = np.ones(len(indices))
    return merged


def development(run, columns):
    root = c.local(c.BASE / run)
    folder = root / "evaluation"
    lock = read(folder / "completion.json")
    check(root / "frozen.json", lock["frozen"])
    for k, v in lock["sha256"].items():
        check(folder / k, v)
    report = read(folder / "results.json")
    if not set(columns) <= set(report["columns"]):
        raise ValueError("Unknown development arm")
    with np.load(folder / "predictions.npz") as z:
        np.testing.assert_array_equal(z["columns"], report["columns"])
        ix = [report["columns"].index(k) for k in columns]
        det = [read(folder / k / "redetection.json") for k in columns]
        vals = {k: z[k] for k in ("paths", "labels", "weights", "original_classes", "original_au")}
        vals.update({k: z[k][:, ix] for k in ("pred_cls", "cosine", "top1_hit", "top5_hit", "au")})
        prev = pack(vals, det)
        gallery = z["gallery"]
    audit = summarize(prev, columns)
    for k, values in audit["metrics"].items():
        for key, v in values.items():
            if v != report["metrics"][k][key]:
                raise ValueError(f"Weight or interval drift: {key}, {k}")
    return prev, gallery


def audit_reference(prior):
    """Confirm that the full Val archives agree on the exact historical positions."""
    full, subset, rows = direct.inputs()
    reference_rows = reference(full, rows)
    root = c.local(c.BASE / prior / "evaluation")
    check(root / "predictions.npz", read(root / "completion.json")["sha256"]["predictions.npz"])
    with np.load(root / "predictions.npz") as old:
        np.testing.assert_array_equal(old["paths"], [full[j].path for j in subset])
        np.testing.assert_array_equal(old["labels"], reference_rows["labels"])
        np.testing.assert_array_equal(
            old["original_classes"], reference_rows["probabilities"].argmax(-1)
        )
        np.testing.assert_array_equal(old["original_au"], reference_rows["au"])
        a = old["original_features"]
        probes = old["features"]
        fixed = old["cosine"]
        arms = old["columns"].tolist()
    b = reference_rows["features"]
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-4)
    return reference_sensitivity(a, b, probes, fixed, arms)


def reference_sensitivity(a, b, probes, fixed, arms):
    """Check both archives on the same saved probes. Never replace a historical score."""

    def cosines(x):
        return np.stack([paired_cosine(x, probes[:, j]) for j in range(len(arms))], axis=1)

    first = cosines(a)
    np.testing.assert_allclose(first, fixed, atol=2e-6, rtol=0)
    np.testing.assert_array_equal(first >= TAU, fixed >= TAU)
    other = cosines(b)
    return dict(
        max_feature_delta=float(np.abs(a - b).max()),
        max_cosine_delta=float(np.abs(other - fixed).max()),
        changed_decisions={
            name: int(np.count_nonzero((other[:, j] >= TAU) != (fixed[:, j] >= TAU)))
            for j, name in enumerate(arms)
        },
    )


def released(items, control):
    """Attach optional frozen Four references without mutating the original selection."""
    if control is None:
        return plus.REMAINING, items
    rows = [dict(t, Four=ref) for t, ref in zip(items, control, strict=True)]
    return ["First0", "First", "Four", "Dplus"], rows


def identical_outputs(data, d):
    """Repeated files still go through ordinary scoring. Audit any batch-size effects."""
    results = {}
    names = data["columns"].tolist()
    sha = data["png_sha256"]
    for i, j in combinations(range(len(names)), 2):
        same = sha[:, i] == sha[:, j]
        if not same.any():
            continue
        results[f"{names[j]}-{names[i]}"] = dict(
            n=int(same.sum()),
            top1=int(np.count_nonzero(d["top1_hit"][same, i] != d["top1_hit"][same, j])),
            fixed=int(
                np.count_nonzero((d["cosine"][same, i] >= TAU) != (d["cosine"][same, j] >= TAU))
            ),
            classifications=int(np.count_nonzero(d["pred_cls"][same, i] != d["pred_cls"][same, j])),
            redetection=int(np.count_nonzero(d["detected"][same, i] != d["detected"][same, j])),
            max_cosine_delta=float(np.abs(d["cosine"][same, i] - d["cosine"][same, j]).max()),
        )
    return results


@torch.inference_mode()
def evaluate(run, prior, prefix=None):
    root = c.local(c.BASE / run)
    dest = c.local(root / "evaluation")
    started = time.perf_counter()
    full, subset, items = reopen(run, prior)
    controls = four.bind(prefix, run, items) if prefix else None
    prefix_lock = digest(c.BASE / prefix / "frozen.json") if prefix else None
    arms, items = released(items, controls)
    old, gallery = development(prior, plus.DEV)
    delta = audit_reference(prior)
    np.testing.assert_array_equal(old["paths"], [full[j].path for j in subset])
    original = reference(full, items)
    index = [t["full_index"] for t in items]
    records = [full[i] for i in index]
    views = [
        dict(
            input=t["input"],
            box=t["box"],
            five=t["five"],
            candidates=[t[k] for k in arms],
            choices={k: dict(slot=j) for j, k in enumerate(arms)},
        )
        for t in items
    ]
    print("Verified disjoint sealed Val output", len(views), arms, flush=True)
    data, m1, head = predictions(
        views, original, candidates=Path("."), history=direct.ARCHIVE / HISTORY
    )
    np.testing.assert_array_equal(gallery, head)
    data["top5_hit"] = np.stack(
        [past.top_five(data["features"][:, j], original["labels"], head) for j in range(len(arms))],
        1,
    )
    if (data["top1_hit"] & ~data["top5_hit"]).any():
        raise ValueError("Top-1 outside Top-5")
    dest.mkdir(exist_ok=False)
    detection = []
    with MediaPipeFaceLandmarker(DETECTOR) as detector:
        for key in arms:
            info, _ = arm(
                key,
                views,
                records,
                data,
                original,
                m1,
                head,
                detector,
                candidates=Path("."),
                output=dest,
            )
            det = info["redetection"]
            detection.append(det)
            write(dest / key / "redetection.json", det)
            print("Measured", key, det["detected"], "of", det["attempted"], flush=True)
    data.update(
        labels=original["labels"],
        paths=np.array([r.path for r in records]),
        models=np.array(MODELS),
        original_classes=original["probabilities"].argmax(-1),
        original_au=original["au"],
        original_features=original["features"],
        weights=np.ones(len(items)),
        threshold=TAU,
        columns=np.array(arms),
        gallery=head,
        png_sha256=np.array([[t[k]["sha256"] for k in arms] for t in items]),
        full_index=np.array(index),
    )
    np.savez_compressed(dest / "predictions.npz", **data)
    d = pack(data, detection)
    report = summarize(d, arms)
    report.update(
        timing={
            k: dict(
                mean_ms=1000 * np.mean([t[k]["seconds"] for t in items]),
                p50_ms=1000 * np.median([t[k]["seconds"] for t in items]),
                p95_ms=1000 * np.percentile([t[k]["seconds"] for t in items], 95),
                peak_mib=max(t[k]["peak_bytes"] for t in items) / 2**20,
            )
            for k in plus.REMAINING
        },
        repeated_png=identical_outputs(data, d),
        evaluation_seconds=time.perf_counter() - started,
        reference_sensitivity=delta,
        cohort="Val complement, uniform weights",
        overlapping_identities=len(set(d["labels"]) & set(old["labels"])),
    )
    write(dest / "results.json", report)
    score.tables(dest, report)
    all_data = census(
        single(old, plus.DEV.index("Dplus")), single(d, arms.index("Dplus")), subset, index
    )
    np.testing.assert_array_equal(all_data["paths"], [r.path for r in full])
    whole = summarize(all_data, ["Dplus"])
    whole.update(cohort="Val census including development images, uniform weights")
    write(dest / "census.json", whole)
    write(
        dest / "completion.json",
        dict(
            frozen=digest(root / "frozen.json"),
            prior=digest(c.BASE / prior / "evaluation/completion.json"),
            four=prefix_lock,
            code=digest(__file__),
            reference=REFERENCE_SEAL,
            features=FEATURES,
            expression=past.M3_LOCK,
            sha256={
                str(p.relative_to(dest)): digest(p)
                for p in dest.rglob("*")
                if p.is_file() and not p.is_symlink()
            },
        ),
    )
    print((dest / "summary.csv").read_text(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=c.name)
    parser.add_argument("--prior", type=c.name, required=True)
    parser.add_argument("--four", type=c.name, help="Optional precommitted four-candidate control")
    args = parser.parse_args()
    torch.set_num_threads(2)
    evaluate(args.run, args.prior, args.four)
