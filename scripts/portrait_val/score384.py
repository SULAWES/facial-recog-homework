"""Score the two sealed LivePortrait endpoints with the archived Val sampling design."""

import csv
import hashlib
from collections import Counter

import numpy as np
import torch
from PIL import Image, ImageDraw

from facial_recog.preprocessing.face_geometry import MediaPipeFaceLandmarker

from . import subset384
from .adapter import motion_mask
from .evaluate import CLASSES, HISTORY, MODELS, TAU, arm, pilot, predictions
from .generate import CACHE
from .protocol import BANK, ROOT, accounting, check, digest, load_png, read, write
from .subset384 import ARMS, CAND, DETECTOR, OUTPUT, REPORT, SUBSET, cohort, source, verify

EVAL = REPORT / "evaluation"


def design(selection):
    """Verify selection probabilities, including the normalization to 2,604 images."""
    sizes = np.array([118, 474, 651, 1361])
    quotas = np.array([57, 83, 96, 148])
    strata = np.asarray([row["stratum"] for row in selection["items"]])
    weights = np.array([row["weight"] for row in selection["items"]])
    np.testing.assert_array_equal(selection["stratum_sizes"], sizes)
    np.testing.assert_array_equal(selection["quotas"], quotas)
    np.testing.assert_array_equal(np.bincount(strata), quotas)
    np.testing.assert_array_equal(weights, sizes[strata] / quotas[strata])
    np.testing.assert_allclose(weights.sum(), 2604)
    return strata, weights


def references(full, ix, rows, *, history=HISTORY, subset=SUBSET):
    path = history / "predictions/pins_val.npz"
    check(path, read(history / "completion.json")["product_sha256"]["predictions/pins_val.npz"])
    check(path, read(subset)["original_sha256"])
    archive = subset.parent / "joint.npz"
    check(archive, "77fc51aea0e3b61a7bea5e2ca7b8005735aec2b56b4e33cd1125b60a72e1b21e")
    weighted = subset.parent / "weighted.json"
    check(weighted, "1ac83c8f4de8051a9029a8d70d10dc3098a6e7f1e2d7c6f73eefbdd7f9c54c6d")
    if read(weighted)["far_threshold"] != TAU:
        raise ValueError("Frozen threshold changed")
    with np.load(path) as ref, np.load(archive) as j:
        np.testing.assert_array_equal(ref["paths"], [r.path for r in full])
        np.testing.assert_array_equal(ref["labels"], [r.label for r in full])
        np.testing.assert_array_equal(j["paths"], ref["paths"][ix])
        np.testing.assert_array_equal(j["labels"], ref["labels"][ix])
        np.testing.assert_array_equal(ref["boxes"][ix], [r["box"] for r in rows])
        return dict(
            features=j["original_features"],
            labels=j["labels"],
            probabilities=np.stack([ref[n + "_fer"][ix] for n in MODELS], axis=1),
            au=ref["pyfeat_au"][ix],
        )


def audit_inputs():
    seal = read(REPORT / "frozen.json")
    check(REPORT / "selection.json", seal["selection_sha256"])
    check(OUTPUT / "plan.json", seal["plan"])
    check(subset384.__file__, seal["code"])
    check(CACHE / "cache.json", seal["cache"])
    check(SUBSET, seal["subset"])
    full, ix = cohort()
    data = read(REPORT / "selection.json")
    rows = data["items"]
    if (
        data["split"] != "val"
        or data["arms"] != list(ARMS)
        or data["canvas_size"] != [256, 256]
        or data["coordinate_space"] != "geometry_canvas"
    ):
        raise ValueError("Wrong experiment")
    if data["counts"] != {k: accounting(rows, k) for k in ARMS}:
        raise ValueError("Failure denominator changed")
    old = ROOT / "portrait_val/selection.json"
    check(old, "01f51c076b77832e36dc6bbe50af9ea36f10d7f7fbd41bf6cfd8e026af95424b")
    overlap = {r["full_index"]: r for r in read(old)["items"] if r["full_index"] in ix}
    calibration = CACHE / "calibration.npz"
    subset384.metadata()
    check(calibration, read(CACHE / "cache.json")["sha256"])
    with np.load(calibration) as f:
        refs = f["references"]
    bank = read(BANK / "manifest.json")["items"]
    thresholds = np.quantile(refs, 0.99, axis=0)
    mask = motion_mask().numpy().ravel()
    same_png = same_choice = 0
    for i, row in zip(ix, rows, strict=True):
        verify(row, i, full[i].path)
        _, _, five, box, signature = source(full[i].path)
        np.testing.assert_array_equal(five, row["five"])
        np.testing.assert_array_equal(box, row["box"])
        if signature != row["source_geometry_digest"]:
            raise ValueError("Source/geometry hash drift")
        for candidate in row["candidates"]:
            if candidate["proxy_seed"] != bank[candidate["proxy"]]["seed"]:
                raise ValueError("Wrong StyleGAN2 seed")
            np.testing.assert_array_equal(
                np.asarray(candidate["expression"])[mask], np.asarray(row["target"])[mask]
            )
            if candidate["valid"]:
                c = np.asarray(candidate["cosine"])
                if (
                    bool((c < thresholds).all()) != candidate["passed"]
                    or float((refs <= c).mean(0).max()) != candidate["risk"]
                ):
                    raise ValueError("Independent filter changed")
        if i in overlap:
            old_row = overlap[i]
            if (
                old_row["source_geometry_digest"] != signature
                or old_row["proxies"] != row["proxies"]
            ):
                raise ValueError("Pilot input changed")
            same_png += sum(
                c.get("sha256") == old_row["candidates"][j]["sha256"]
                for j, c in enumerate(row["candidates"])
            )
            same_choice += int(old_row["choices"]["four"]["slot"] == row["choices"]["four"]["slot"])
    return data, full, ix, dict(samples=len(overlap), same_png=same_png, same_choice=same_choice)


def interval(values, labels, weights):
    """Weighted image estimate with paired, identity-cluster percentile intervals."""
    keys, idx = np.unique(labels, return_inverse=True)
    totals = np.bincount(idx, weights=weights * values)
    counts = np.bincount(idx, weights=weights)
    draws = np.random.default_rng(42).integers(len(keys), size=(5000, len(keys)))
    means = totals[draws].sum(1) / counts[draws].sum(1)
    return dict(
        mean=float(np.average(values, weights=weights)),
        ci95=np.percentile(means, [2.5, 97.5]).tolist(),
    )


def expression(y, pred, w):
    matrix = np.zeros((7, 7), dtype=float)
    np.add.at(matrix, (y, pred), w)
    support = matrix.sum(1)
    if (support <= 0).any():
        raise ValueError("Missing original class")
    return dict(
        ecr=float(np.trace(matrix) / matrix.sum()),
        macro_ecr=float((matrix.diagonal() / support).mean()),
        transition_matrix=matrix.tolist(),
    )


def redetection(det, w):
    ids = det["indices"]
    if (
        det["attempted"] != len(w)
        or len(ids) + len(det["failures"]) != len(w)
        or det["detected"] != len(ids)
        or ids != sorted(set(ids))
        or len(ids) != len(det["cosine"])
    ):
        raise ValueError("Inconsistent redetection coverage")
    ok = np.zeros(len(w), bool)
    ok[ids] = True
    accepted = np.zeros(len(w), bool)
    accepted[ids] = np.array(det["cosine"]) >= TAU
    return dict(
        detected=float(w[ok].sum() / w.sum()),
        tar_detected=float(w[accepted].sum() / w[ok].sum()) if ids else None,
        verified_over_all=float(w[accepted].sum() / w.sum()),
    )


def comparison(rows, *, output=EVAL, extra=()):
    labels = ["Source", "First", "Pick 4", *[key.title() for key in extra]]
    tile = 174
    sheet = Image.new("RGB", (len(labels) * tile, len(rows) * tile + 22), "white")
    draw = ImageDraw.Draw(sheet)
    for j, label in enumerate(labels):
        draw.text((j * tile + 4, 4), label, fill="black")
    for i, row in enumerate(rows):
        images = [source(row["input"])[0]]
        for key in (*ARMS, *extra):
            c = row["candidates"][row["choices"][key]["slot"]]
            images.append(load_png(CAND / c["png"], c["sha256"]))
        for j, x in enumerate(images):
            sheet.paste(
                Image.fromarray(x).resize((tile, tile), Image.Resampling.LANCZOS),
                (j * tile, 22 + i * tile),
            )
    sheet.save(output / "comparison.png")


@torch.inference_mode()
def main():
    data, full, ix, overlap = audit_inputs()
    rows = data["items"]
    original = references(full, ix, rows)
    truth = original["probabilities"].argmax(-1)
    strata, w = design(read(SUBSET))
    EVAL.mkdir(exist_ok=False)
    print("Pilot replay", overlap, flush=True)
    records = [full[i] for i in ix]
    failures = Counter(r["failure"] for row in rows for r in row["candidates"] if not r["valid"])
    write(EVAL / "coverage.json", dict(counts=data["counts"], candidate_failures=dict(failures)))
    pred, m1, gallery = predictions(rows, original, candidates=CAND)
    packet = pilot(rows, pred)
    packet.update(weights=w, strata=strata)
    np.savez_compressed(EVAL / "val_candidates.npz", **packet)
    np.savez_compressed(
        EVAL / "predictions.npz",
        paths=packet["paths"],
        labels=original["labels"],
        original_classes=truth,
        **pred,
    )
    if any(d["failed"] for d in data["counts"].values()):
        raise ValueError("Incomplete coverage; see coverage.json. No full scores.")
    labels = original["labels"]
    result = {}
    vectors = {}
    summary = []
    with MediaPipeFaceLandmarker(DETECTOR) as detector:
        for name in ARMS:
            raw, v = arm(
                name,
                rows,
                records,
                pred,
                original,
                m1,
                gallery,
                detector,
                candidates=CAND,
                output=EVAL,
            )
            vectors[name] = v
            slots = np.array([r["choices"][name]["slot"] for r in rows])
            chosen = pred["pred_cls"][np.arange(len(rows)), slots]
            metrics = {k: interval(x, labels, w) for k, x in v.items()}
            m3 = {n: expression(truth[:, j], chosen[:, j], w) for j, n in enumerate(MODELS)}
            aligned = redetection(raw["redetection"], w)
            result[name] = dict(
                unweighted=raw, metrics=metrics, m3=m3, redetection=aligned, slots=slots.tolist()
            )
            summary.append(
                dict(
                    arm=name,
                    attempts=len(rows),
                    **{k: q["mean"] for k, q in metrics.items()},
                    **aligned,
                    **{n + "_" + k: m3[n][k] for n in MODELS for k in ("ecr", "macro_ecr")},
                )
            )
            print(name, summary[-1], flush=True)
    paired = {}
    for k, x in vectors["four"].items():
        delta = x.astype(float) - vectors["first"][k]
        paired[k] = dict(
            **interval(delta, labels, w),
            higher=int((delta > 0).sum()),
            lower=int((delta < 0).sum()),
        )
    with (EVAL / "weighted.csv").open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    workers = data["workers"]
    wall = max(v["end"] for v in workers) - min(v["start"] for v in workers)
    timing = dict(
        wall_seconds=wall,
        workers=len(workers),
        per_worker_peak_mib=max(v["peak_mib"] for v in workers),
        mean_first_ms=float(np.mean([r["first_ms"] for r in rows])),
        mean_four_ms=float(np.mean([r["ms"] for r in rows])),
    )
    picks = result["four"]["slots"]
    changed = np.array(picks) != 0
    comparison([rows[i] for i in np.linspace(0, len(rows) - 1, 10, dtype=int)])
    write(
        EVAL / "results.json",
        dict(
            arms=result,
            paired=paired,
            threshold=TAU,
            classes=CLASSES,
            identities=len(set(labels)),
            order=packet["paths"].tolist(),
            samples=len(ix),
            changed=int(changed.sum()),
            weighted_changed=float(np.average(changed, weights=w)),
            passed=int(packet["passed"].sum()),
            valid=int(packet["valid"].sum()),
            overlap=overlap,
            timing=timing,
        ),
    )
    write(
        EVAL / "completion.json",
        dict(
            selection=digest(REPORT / "selection.json"),
            samples=len(ix),
            threshold=TAU,
            order_sha256=hashlib.sha256("\n".join(packet["paths"]).encode()).hexdigest(),
            sha256={
                str(p.relative_to(EVAL)): digest(p)
                for p in EVAL.rglob("*")
                if p.is_file() and not p.is_symlink()
            },
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
