"""Offline paired comparison of frozen A, C and C+ on the original 384 Pins Val rows."""

import csv
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from . import cplus384 as cp
from . import score_motion384 as ref
from .protocol import check, digest, read, write

EVIDENCE = "ea9e2a1cadb2ddb14d092c21f915020359f6d47ab89f3b4af37f87f8544cfe18"
OUT = cp.REPORT / "evaluation"
REGIONS = {
    "brow": ([1, 2, 4], [0, 1]),
    "eyes": ([5, 6], [2, 3]),
    "corners": ([12, 15], [4]),
    "opening": ([25, 26], [5]),
}


def gain(residual, delta, w):
    """Ratio of weighted energies. Keep the original, unclipped r and all rows."""
    if (
        residual.ndim != 2
        or residual.shape != delta.shape
        or w.shape != (len(delta),)
        or not all(np.isfinite(v).all() for v in (residual, delta, w))
        or (w <= 0).any()
    ):
        raise ValueError("Invalid or unpaired AU rows")
    den = w @ np.square(residual).sum(1)
    if den <= 0:
        raise ValueError("Zero source energy")
    return float(1 - (w @ np.square(residual - delta).sum(1)) / den)


def motion(plan, prior, items, rows, w):
    solutions = plan["solutions"]
    base = np.array([r["f_base"] for r in prior])
    residual = np.array([r["f_source"] for r in prior]) - base
    source = np.array([r["landmarks"] for r in rows])
    a = np.array(
        [row["candidates"][r["slot"]]["landmarks"] for row, r in zip(rows, prior, strict=True)]
    )
    result = dict(status=Counter(s["status"] for s in solutions), actions=plan["actions"])
    for name, records, key in [("C", prior, "f_C"), ("Cplus", items, "f_plus")]:
        edits = [r[name] for r in records]
        accept = np.array([c["accepted"] for c in edits], bool)
        raw = np.array([t[key] for t in items]) - base
        linear = np.array([s[name]["linear"] for s in solutions])
        changes = dict(linear=linear, raw=raw, final=np.where(accept[:, None], raw, 0))
        signals = np.array([c.get("landmarks", [np.nan] * 6) for c in edits])
        final = np.where(accept[:, None], signals, a)
        if not np.isfinite(final).all():
            raise ValueError("Missing final geometry")
        regions = {}
        for label, (aus, cols) in REGIONS.items():
            au = [cp.old.AU_ORDER.index(k) for k in aus]

            def mae(x, cols=cols):
                return float(np.average(np.abs(x - source)[:, cols].mean(1), weights=w))

            regions[label] = dict(
                G={k: gain(residual[:, au], v[:, au], w) for k, v in changes.items()},
                geometry_A=mae(a),
                geometry_final=mae(final),
            )
        obj = np.array([s[name]["objective"] for s in solutions])
        result[name] = dict(
            G={k: gain(residual, v, w) for k, v in changes.items()},
            regions=regions,
            reasons=Counter(c["reason"] for c in edits),
            geometry_missing=int((~np.isfinite(signals).all(1)).sum()),
            objective_mean=float(np.mean(obj)),
            objective_weighted=float(np.average(obj, weights=w)),
            max_violations={
                k: max(s[name][k] for s in solutions) for k in ("norm_violation", "box_violation")
            },
        )
    return result


def views_for(rows, prior, items):
    slots = dict(
        A=np.zeros(ref.N, int),
        C=np.array([int(r["C"]["accepted"]) for r in prior]),
        Cplus=np.array([2 * int(t["Cplus"]["accepted"]) for t in items]),
    )
    raw, views = [], []
    for i, (row, r, t) in enumerate(zip(rows, prior, items, strict=True)):
        geom = dict(input=row["input"], box=row["box"], five=row["five"])
        a, c, plus = row["candidates"][r["slot"]], r["C"], t["Cplus"]
        candidates = [
            dict(a, png=str(ref.CAND / a["png"])),
            dict(c, png=str(ref.NEW / c["png"])),
            dict(plus, png=str(cp.raw_path(plus, t["action"]))),
        ]
        choices = {k: dict(slot=int(v[i])) for k, v in slots.items()}
        for name, edit in (("C", c), ("Cplus", plus)):
            if candidates[slots[name][i]]["sha256"] != edit["final_sha256"]:
                raise ValueError("Final hash mismatch")
        views.append(dict(**geom, candidates=candidates, choices=choices))
        raw.append(dict(**geom, candidates=[candidates[2] if t["action"] == "render" else {}]))
    return slots, raw, views


def merge_columns(old, new, actions):
    if old.shape[:2] != (len(actions), 3) or new.shape != (len(actions), 1, *old.shape[2:]):
        raise ValueError("Mismatched offline columns")
    indices = np.array([dict(render=2, reuse=2, base=0)[a] for a in actions])
    plus = old[np.arange(len(actions)), indices].copy()
    render = np.array([a == "render" for a in actions])
    plus[render] = new[render, 0]
    return np.stack([old[:, 0], old[:, 2], plus], axis=1)


def archived(rows, prior, original, strata, w, sha, slots):
    check(ref.OUT / "completion.json", EVIDENCE)
    seal = read(ref.OUT / "completion.json")
    if seal["frozen"] != cp.ARCHIVE:
        raise ValueError("Mismatched old evaluation seal")
    for f in ("predictions.npz", "results.json"):
        check(ref.OUT / f, seal["sha256"][f])
    drafts, index, missing = ref.baseline(rows, prior, original, w, strata)
    with np.load(ref.OUT / "predictions.npz") as f:
        p = dict(f)
    for k, expected in dict(
        paths=[row["input"] for row in rows],
        labels=original["labels"],
        original_classes=original["probabilities"].argmax(-1),
        weights=w,
        strata=strata,
        models=ref.MODELS,
        threshold=ref.TAU,
        columns=["A", "B_raw", "C_raw"],
        A=slots["A"],
        C=slots["C"] * 2,
    ).items():
        np.testing.assert_array_equal(p[k], expected)
    np.testing.assert_array_equal(p["png_sha256"][:, [0, 2]], sha[:, :2])
    for k in ("top1_hit", "cosine", "pred_cls", "au"):
        np.testing.assert_array_equal(p[k][:, 0], drafts[k][index])
    return p, missing


def score_arms(slots, views, pred, original, records, w, m1, gallery):
    boot = ref.Paired(original["labels"], w)
    aux = np.array([[c.get("errors", [np.nan] * 3) for c in row["candidates"]] for row in views])
    stats, estimates = {}, {}
    previous = read(ref.OUT / "results.json")["arms"]
    with ref.MediaPipeFaceLandmarker(ref.DETECTOR) as detector:
        for name, nn in slots.items():
            rec, _ = ref.arm(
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
            write(OUT / name / "redetection.json", det)
            vectors = ref.vectors(pred, original, (ref.INDEX, nn), boot, aux, det)
            estimates[name] = vectors
            metrics = {k: ref.estimate(v) for k, v in vectors.items()}
            if name in ("A", "C"):
                for key in (
                    "top1",
                    "tar",
                    "scratch",
                    "scratch_macro",
                    "nonneutral",
                    "mean_ecr",
                    "pyfeat_au",
                ):
                    np.testing.assert_allclose(
                        metrics[key]["mean"], previous[name]["metrics"][key]["mean"]
                    )
            stats[name] = dict(
                metrics=metrics,
                attempts=len(nn),
                detected=det["detected"],
                top1_under_10=bool(metrics["top1"]["mean"] < 0.10),
            )
            print(name, det["detected"], metrics["scratch"], flush=True)
    pairs = {
        f"Cplus_minus_{name}": {
            k: ref.estimate(v - estimates[name][k]) for k, v in estimates["Cplus"].items()
        }
        for name in ("C", "A")
    }
    return stats, pairs


def export(result):
    write(OUT / "results.json", result)
    with (OUT / "weighted.csv").open("x") as f:
        writer = csv.DictWriter(f, fieldnames=["arm", *result["arms"]["A"]["metrics"]])
        writer.writeheader()
        for name, entry in result["arms"].items():
            writer.writerow(dict(arm=name, **{k: v["mean"] for k, v in entry["metrics"].items()}))
    with (OUT / "paired.csv").open("x") as f:
        writer = csv.writer(f)
        writer.writerow(["pair", "metric", "delta", "lower", "upper", "valid_draws"])
        for pair, metrics in result["paired"].items():
            for k, v in metrics.items():
                writer.writerow(
                    [pair, k, v["mean"], *(v["ci95"] or (None, None)), v["valid_draws"]]
                )
    write(
        OUT / "completion.json",
        dict(
            frozen=digest(cp.REPORT / "frozen.json"),
            archive=EVIDENCE,
            code={f.name: digest(f) for f in Path(__file__).parent.glob("*.py")},
            sha256={
                str(f.relative_to(OUT)): digest(f)
                for f in OUT.rglob("*")
                if f.is_file() and not f.is_symlink()
            },
        ),
    )


@torch.inference_mode()
def main():
    start = time.time()
    plan, items = cp.sealed()
    doc, rows, full, ix = ref.sealed()
    prior = doc["items"]
    original = ref.references(full, ix, rows)
    strata, w = ref.design(read(ref.SUBSET))
    slots, raw, views = views_for(rows, prior, items)
    sha = np.array([[c["sha256"] for c in row["candidates"]] for row in views])
    p, missing = archived(rows, prior, original, strata, w, sha, slots)
    diag = motion(plan, prior, items, rows, w)
    print("G", diag["C"]["G"], diag["Cplus"]["G"], flush=True)
    torch.cuda.reset_peak_memory_stats()
    new, m1, gallery = ref.predictions(raw, original, candidates=Path("."))
    actions = [t["action"] for t in items]
    pred = {k: merge_columns(p[k], v, actions) for k, v in new.items()}
    OUT.mkdir(exist_ok=False)
    np.savez_compressed(
        OUT / "predictions.npz",
        **pred,
        **slots,
        paths=p["paths"],
        labels=p["labels"],
        original_classes=p["original_classes"],
        weights=w,
        strata=strata,
        columns=["A", "C_raw", "Cplus_raw"],
        png_sha256=sha,
        threshold=ref.TAU,
        models=ref.MODELS,
        actions=actions,
        missing104=missing,
    )
    stats, pairs = score_arms(slots, views, pred, original, [full[i] for i in ix], w, m1, gallery)
    truth = p["original_classes"][:, 0]
    outputs = {k: pred["pred_cls"][ref.INDEX, v, 0] for k, v in slots.items()}
    groups = dict(all=np.ones(len(w), bool), missing104=missing, nonneutral=truth != ref.NEUTRAL)
    changes = {
        name: {
            g: ref.transitions(truth, outputs[name], outputs["Cplus"], mask)
            for g, mask in groups.items()
        }
        for name in ("C", "A")
    }
    timing = dict(
        ten=read(cp.REPORT / "ten.json"),
        remaining=read(cp.REPORT / "remaining.json"),
        renders=sum(t["renders"] for t in items),
        new_inference=sum("png" in r["candidates"][0] for r in raw),
        evaluation=time.time() - start,
        eval_mib=torch.cuda.max_memory_allocated() / 2**20,
    )
    export(
        dict(
            arms=stats,
            paired=pairs,
            changes_to_Cplus=changes,
            motion=diag,
            timing=timing,
            samples=len(w),
            identities=len(np.unique(p["labels"])),
            threshold=ref.TAU,
            classes=ref.CLASSES,
        )
    )
    print(changes, timing, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
