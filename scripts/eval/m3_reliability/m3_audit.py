"""M3 archive-only diagnostics for the frozen ddf156e experiment. No inference or selection."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.portrait_val.motion_metrics import Paired, estimate

MODELS = ("scratch", "pretrained", "emotieff", "poster", "pyfeat")
CLASSES = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")
POOLS = {"L0": (0,), "S0": (4,), "A": (0, 1, 2, 3), "S4": (4, 5, 6, 7), "Mix4": (0, 1, 6, 7)}
SIZES = np.array([118, 474, 651, 1361])
QUOTAS = np.array([57, 83, 96, 148])


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(path, expected):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    require(digest.hexdigest() == expected, f"Wrong SHA-256 for {path}")


def write(path, payload):
    with path.open("x", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, allow_nan=False)


# Pin the two manifests themselves before following any paths into the release.
SEALS = {
    "m3_external_v2": "8d4c10d5db8997fc29908f41858fce045c792956f1872064ec0e0621c2ff810f",
    "portrait_val384_swap224/evaluation": (
        "4e62727d05bf7b50217b54c5deab7607c9016609d932af5355501be6c6ae596b"
    ),
}


def verify_release(root):
    for folder, digest in SEALS.items():
        check(root / folder / "completion.json", digest)
    ext = root / "m3_external_v2"
    meta = read(ext / "completion.json")
    check(ext / "assets.json", meta["lock"])
    require(
        meta["status"] == "completed"
        and tuple(meta["evaluators"]) == MODELS
        and tuple(read(ext / "assets.json")["classes"]) == CLASSES,
        "M3 lock mismatch",
    )


def ledger(folder, pins, swap, rows):
    """Verify frozen slots and hashes without re-selecting any images."""
    check(folder / "frozen.json", read(folder / "evaluation/completion.json")["frozen"])
    check(folder / "selection.json", read(folder / "frozen.json")["selection.json"])
    data = read(folder / "selection.json")
    items = data["items"]
    require(data["split"] == "val" and len(items) == len(rows), "Wrong split or ledger length")
    for i, (item, row) in enumerate(zip(items, rows, strict=True)):
        require(
            item["full_index"] == row
            and item["input"] == swap["paths"][i]
            and np.array_equal(item["box"], pins["boxes"][row]),
            "Input or geometry mismatch",
        )
        candidates = item["candidates"]
        require(len(candidates) == 8, "Wrong number of slots")
        for j, c in enumerate(candidates):
            require(
                c["slot"] == j % 4
                and c["valid"]
                and c["proxy"] == swap["proxy"][i, j]
                and c["passed"] == swap["passed"][i, j]
                and c["sha256"] == swap["png_sha256"][i, j] != "",
                "Candidate mismatch",
            )
        for arm, pool in POOLS.items():
            chosen = item["choices"][arm]
            j = swap[arm][i]
            require(
                chosen["column"] == j
                and chosen["slot"] == pool.index(j)
                and chosen["sha256"] == candidates[j]["sha256"],
                "Frozen choice mismatch",
            )
    return items


def load_data(root):
    """Verify the three archive hashes. Load only model outputs and linkage fields."""
    verify_release(root)
    sources = {}
    ext = root / "m3_external_v2"
    swap = root / "portrait_val384_swap224" / "evaluation"

    def read_npz(folder, name, fields):
        metadata = json.loads((folder / "completion.json").read_text(encoding="utf-8"))
        path = folder / name
        expected = metadata["product_sha256" if folder == ext else "sha256"][name]
        with path.open("rb") as f:
            h = hashlib.sha256()
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
            require(h.hexdigest() == expected, f"SHA-256 mismatch: {path}")
            sources[str(path.relative_to(root))] = expected
            f.seek(0)
            with np.load(f, allow_pickle=False) as z:
                if folder == ext:
                    require(str(z["lock"]) == metadata["lock"], f"Asset mismatch: {path}")
                return {key: z[key] for key in fields}

    originals = ["paths", "labels"] + [m + "_fer" for m in MODELS]
    fer = read_npz(ext, "predictions/fer_test.npz", originals)
    pins = read_npz(ext, "predictions/pins_val.npz", [*originals, "boxes"])
    fields = [
        "paths",
        "labels",
        "models",
        "columns",
        "strata",
        "weights",
        "has_png",
        "png_sha256",
        "proxy",
        "cosine",
        "threshold",
        "valid",
        "passed",
        "original_classes",
        "pred_cls",
        "top1_hit",
    ]
    candidates = read_npz(swap, "predictions.npz", [*fields, *MODELS, *POOLS])
    return fer, pins, candidates, sources


def probabilities(a, shape):
    require(
        a.shape == (*shape, 7)
        and np.isfinite(a).all()
        and a.min() >= 0
        and a.max() <= 1
        and np.allclose(a.sum(-1), 1, rtol=0, atol=2e-6),
        "Invalid probability tensor",
    )
    return a.astype(float)


def validate(fer, pins, swap):
    for data, size, classes in ((fer, 7178, 7), (pins, 2604, 105)):
        require(
            data["paths"].shape == data["labels"].shape == (size,)
            and len(np.unique(data["paths"])) == size,
            "Invalid paths or sample count",
        )
        require(
            data["labels"].dtype.kind in "iu"
            and np.array_equal(np.unique(data["labels"]), np.arange(classes)),
            "Unexpected FER classes or Pins IDs",
        )
    n = 384
    path_to_row = {path: i for i, path in enumerate(pins["paths"])}
    rows = np.array([path_to_row.get(path, -1) for path in swap["paths"]])
    require(
        rows.shape == (n,) and rows[0] >= 0 and (np.diff(rows) > 0).all(),
        "Subset row absent, duplicated or out of order",
    )
    require(
        np.array_equal(pins["labels"][rows], swap["labels"])
        and len(np.unique(swap["labels"])) == 102,
        "Identity linkage changed",
    )
    require(
        tuple(swap["models"]) == MODELS
        and tuple(swap["columns"]) == tuple("L0 L1 L2 L3 S0 S1 S2 S3".split()),
        "Wrong model or candidate order",
    )
    for key in ("valid", "passed", "has_png", "top1_hit"):
        require(swap[key].dtype == bool and swap[key].shape == (n, 8), f"Invalid {key}")
    require(swap["valid"].all() and swap["has_png"].all(), "Incomplete candidate ledger")
    for key, slots in POOLS.items():
        col = swap[key]
        require(
            col.shape == (n,) and col.dtype.kind in "iu" and np.isin(col, slots).all(),
            f"Invalid {key} slot",
        )
    require(swap["passed"][np.arange(n), swap["A"]].all(), "Unexpected A fallback")
    strata = swap["strata"]
    require(
        strata.shape == (n,)
        and strata.dtype.kind in "iu"
        and np.isin(strata, np.arange(4)).all()
        and np.array_equal(np.bincount(strata.astype(int)), QUOTAS),
        "Stratum mismatch",
    )
    require(np.array_equal(swap["weights"], (SIZES / QUOTAS)[strata]), "Weight mismatch")

    def stack(data):
        return np.stack(
            [probabilities(data[m + "_fer"], data["labels"].shape) for m in MODELS], axis=1
        )

    f, p = stack(fer), stack(pins)
    q = np.stack([probabilities(swap[m], (n, 8)) for m in MODELS], axis=2)
    require(
        np.array_equal(p[rows].argmax(-1), swap["original_classes"])
        and np.array_equal(q.argmax(-1), swap["pred_cls"]),
        "Argmax replay failed",
    )
    return f, p, q, rows


def ratio(x, y):
    return float(x / y) if y else None


def mean(a, w=None):
    return float(np.average(a, weights=w)) if len(a) else None


def fer_report(p, labels):
    """FER has categorical expression labels. Rows of each confusion matrix are ground truth."""
    metrics, classes, calibration = {}, [], []
    for j, model in enumerate(MODELS):
        prob = p[:, j]
        pred, conf = prob.argmax(1), prob.max(1)
        correct = pred == labels
        cm = np.zeros((7, 7), int)
        np.add.at(cm, (labels, pred), 1)
        for i, name in enumerate(CLASSES):
            tp, support, predicted = int(cm[i, i]), int(cm[i].sum()), int(cm[:, i].sum())
            classes.append(
                dict(
                    model=model,
                    truth=name,
                    n=support,
                    predicted_n=predicted,
                    precision=ratio(tp, predicted),
                    recall=ratio(tp, support),
                    f1=ratio(2 * tp, support + predicted),
                )
            )
        bins = np.minimum((conf * 10).astype(int), 9)
        ece = 0.0
        cuts = [(f"bin_{i}", bins == i) for i in range(10)]
        for label, mask in cuts + [("ge_0.70", conf >= 0.70), ("ge_0.80", conf >= 0.80)]:
            accuracy, confidence = mean(correct[mask]), mean(conf[mask])
            calibration.append(
                dict(
                    model=model,
                    group=label,
                    n=int(mask.sum()),
                    coverage=mean(mask),
                    confidence=confidence,
                    accuracy=accuracy,
                )
            )
            if label.startswith("bin_") and mask.any():
                ece += mean(mask) * abs(accuracy - confidence)
        metrics[model] = dict(
            accuracy=mean(correct),
            ece10=ece,
            confusion=cm.tolist(),
            macro_f1=mean([c["f1"] for c in classes[-7:]]),
            macro_recall=mean([c["recall"] for c in classes[-7:]]),
        )
    return metrics, classes, calibration


def original_groups(p):
    y = p.argmax(-1)
    margin = np.diff(np.sort(p, axis=-1)[..., -2:], axis=-1)[..., 0]
    votes = (y[:, :, None] == y[:, None, :]).sum(-1) - 1
    return y, margin, votes


def group_labels(y):
    yield "all", np.ones(len(y), bool)
    for k, name in enumerate(CLASSES):
        yield name, y == k


def pins_report(p):
    """Agreement counts exclude the current model. No expression accuracy for Pins."""
    y, margin, votes = original_groups(p)
    report = []
    for j, model in enumerate(MODELS):
        for label, mask in group_labels(y[:, j]):
            c = p[mask, j].max(-1)
            vals = votes[mask, j]
            report.append(
                dict(
                    model=model,
                    original=label,
                    n=len(vals),
                    share=mean(mask),
                    confidence=mean(c),
                    margin=mean(margin[mask, j]),
                    agree_mean=mean(vals),
                    ge70=mean(c >= 0.70),
                    ge80=mean(c >= 0.80),
                    **{f"agree_{v}_n": int((vals == v).sum()) for v in range(5)},
                )
            )
    return report


def slice_masks(y, margin, votes):
    full = np.ones(len(y), bool)
    margins = [
        ("all", full),
        ("lt10", margin < 0.10),
        ("10to30", (margin >= 0.10) & (margin < 0.30)),
        ("ge30", margin >= 0.30),
    ]
    agreements = [("all", full), ("0-1", votes < 2), ("2", votes == 2), ("3-4", votes >= 3)]
    for label, c in group_labels(y):
        for band, b in margins:
            for group, g in agreements:
                yield dict(original=label, margin=band, agree=group), c & b & g


def expected_agreement(src, dst, weights):
    """Independent draws from the two weighted label marginals, not a shuffled output."""
    a = np.bincount(src, weights=weights, minlength=7) / weights.sum()
    b = np.bincount(dst, weights=weights, minlength=7) / weights.sum()
    expected = float(a @ b)
    observed = mean(src == dst, weights)
    return dict(
        observed=observed,
        independent=expected,
        kappa=ratio(observed - expected, 1 - expected) if expected < 1 - 1e-12 else None,
    )


def clustered_rates(values, groups, weights, labels):
    """One shared resample for every metric. Identities stay paired within all arms."""
    boot = Paired(labels, weights)
    out = []
    for label, mask in groups:
        for name, x in values.items():
            stats = estimate(boot.ratio(x, mask))
            lo, hi = stats["ci95"] or (None, None)
            out.append(
                dict(
                    original=label,
                    n=int(mask.sum()),
                    identities=len(np.unique(labels[mask])),
                    metric=name,
                    value=stats["mean"],
                    low=lo,
                    high=hi,
                    valid_draws=stats["valid_draws"],
                )
            )
    return out


def paired_intervals(p, q, swap):
    y = p[:, 0].argmax(-1)
    match = q[:, :, 0].argmax(-1) == y[:, None]
    idx = np.arange(len(y))
    hit = {k: match[idx, swap[k]].astype(float) for k in POOLS}
    eligible = (match[:, :4] & swap["passed"][:, :4]).any(1)
    orig_conf = p[:, 0].max(1)
    groups = list(group_labels(y)) + [
        ("confidence_ge70", orig_conf >= 0.70),
        ("confidence_ge80", orig_conf >= 0.80),
    ]
    return clustered_rates(
        {
            "A": hit["A"],
            "A_minus_L0": hit["A"] - hit["L0"],
            "S4_minus_A": hit["S4"] - hit["A"],
            "Mix4_minus_A": hit["Mix4"] - hit["A"],
            "L_passed_coverage_minus_A": eligible - hit["A"],
        },
        groups,
        swap["weights"],
        swap["labels"],
    )


def outcomes(y, q, swap):
    """All four draft matches are diagnostic only. A stays frozen."""
    idx = np.arange(len(y))
    live = q[:, :4, 0].argmax(-1) == y[:, None]
    available = live.any(1)
    eligible = (live & swap["passed"][:, :4]).any(1)
    kept = live[idx, swap["A"]]
    reasons = dict(
        kept=kept, no_match=~available, blocked=available & ~eligible, ranked_out=eligible & ~kept
    )
    require((sum(x.astype(int) for x in reasons.values()) == 1).all(), "Nonexclusive causes")
    return dict(available=available, eligible=eligible, **reasons)


def paired_report(p, q, swap):
    """Rows are paired by validate(). All slices are fixed from original scratch predictions."""
    pred, margin, votes = original_groups(p)
    y = pred[:, 0]
    w = swap["weights"]
    idx = np.arange(len(y))
    paired, attribution, transitions, overall = [], [], [], {}
    subsets = list(slice_masks(y, margin[:, 0], votes[:, 0]))
    for key in POOLS:
        slot = swap[key]
        chosen = q[idx, slot]
        match = chosen.argmax(-1) == pred
        z = chosen[:, 0].argmax(-1)
        tv = np.abs(p[:, 0] - chosen[:, 0]).sum(1) / 2
        dropped = p[idx, 0, y] - chosen[idx, 0, y]
        identity = swap["top1_hit"][idx, slot]
        rates = [mean((z == y)[y == k], w[y == k]) for k in range(7)]
        overall[key] = dict(
            ecr=mean(z == y, w),
            macro=mean(rates),
            top1=mean(identity, w),
            ecr_by_model={m: mean(match[:, j], w) for j, m in enumerate(MODELS)},
        )
        overall[key]["chance_by_model"] = {
            m: expected_agreement(pred[:, j], chosen[:, j].argmax(-1), w)
            for j, m in enumerate(MODELS)
        }
        for group, mask in subsets:
            if key != "A" and (group["margin"] != "all" or group["agree"] != "all"):
                continue
            weights = w[mask]
            paired.append(
                dict(
                    arm=key,
                    **group,
                    n=int(mask.sum()),
                    weight_share=weights.sum() / w.sum(),
                    retained_n=int((mask & (z == y)).sum()),
                    ecr=mean((z == y)[mask], weights),
                    mean_tv=mean(tv[mask], weights),
                    original_label_p_drop=mean(dropped[mask], weights),
                    flip_mean_tv=mean(tv[mask & (z != y)], w[mask & (z != y)]),
                )
            )
        for i, source in enumerate(CLASSES):
            for j, dest in enumerate(CLASSES):
                mask = (y == i) & (z == j)
                transitions.append(
                    dict(
                        arm=key,
                        original=source,
                        output=dest,
                        n=int(mask.sum()),
                        weight=w[mask].sum(),
                        row_rate=ratio(w[mask].sum(), w[y == i].sum()),
                    )
                )
    events = outcomes(y, q, swap)
    for group, mask in subsets:
        row = dict(**group, n=int(mask.sum()), weight_share=w[mask].sum() / w.sum())
        for key, event in events.items():
            row[key + "_n"] = int((event & mask).sum())
            row[key + "_rate"] = mean(event[mask], w[mask])
            row[key + "_share"] = w[event & mask].sum() / w.sum()
        attribution.append(row)
    return overall, paired, attribution, transitions


def gap_by_class(p, q, swap):
    """Exact additive accounting of ECR minus seven-class macro ECR for frozen A."""
    chosen = q[np.arange(len(p)), swap["A"]]
    source = p.argmax(-1)
    retained = source == chosen.argmax(-1)
    w = swap["weights"]
    table = []
    for j, model in enumerate(MODELS):
        masks = [source[:, j] == k for k in range(len(CLASSES))]
        rates = [mean(retained[m, j], w[m]) for m in masks]
        full = all(r is not None for r in rates)
        macro = mean(rates) if full else None
        ecr = mean(retained[:, j], w)
        for name, mask, rate in zip(CLASSES, masks, rates, strict=True):
            share = w[mask].sum() / w.sum()
            table.append(
                dict(
                    model=model,
                    arm="A",
                    original=name,
                    n=int(mask.sum()),
                    weight_share=share,
                    class_ecr=rate,
                    ecr=ecr,
                    macro7=macro,
                    gap=ecr - macro if full else None,
                    contribution=(share - 1 / len(CLASSES)) * (rate - macro) if full else None,
                )
            )
        if full:
            total = sum(r["contribution"] for r in table[-len(CLASSES) :])
            require(abs(total - (ecr - macro)) < 1e-10, "Macro gap failed to reconcile")
    return table


def check_baseline(overall, row):
    require(
        [row[k + "_n"] for k in ("kept", "no_match", "blocked", "ranked_out")] == [195, 104, 7, 78],
        "Historical partition changed",
    )
    for actual, expected in [
        (overall["A"]["ecr"], 0.5712),
        (overall["A"]["macro"], 0.3585),
        (overall["L0"]["ecr"], 0.4986),
        (overall["A"]["top1"], 0.0157),
    ]:
        require(abs(actual - expected) < 0.000051, "Historical rate mismatch")


def compare_models(p, q, swap):
    """Paired sensitivity to changing evaluator only. Never fill absent classes with zero."""
    boot = Paired(swap["labels"], swap["weights"])
    source = p.argmax(-1)
    hit = source == q[np.arange(len(p)), swap["A"]].argmax(-1)
    rows = []
    for j, name in enumerate(MODELS):
        ecr = boot.ratio(hit[:, j])
        classes = [boot.ratio(hit[:, j], source[:, j] == k) for k in range(7)]
        macro = np.mean(classes, axis=0)
        if j == 0:
            reference = ecr, macro
        for metric, values in (
            ("ecr", ecr),
            ("macro7", macro),
            ("ecr_delta", ecr - reference[0]),
            ("macro7_delta", macro - reference[1]),
        ):
            stats = estimate(values)
            lo, hi = stats["ci95"] or (None, None)
            rows.append(
                dict(
                    model=name,
                    metric=metric,
                    value=stats["mean"],
                    low=lo,
                    high=hi,
                    valid_draws=stats["valid_draws"],
                )
            )
    return rows


def confident(p, rows, q, swap):
    """Use original probabilities only. Count support separately in Val and in the sample."""
    table = []
    hit = p[rows].argmax(-1) == q[np.arange(len(rows)), swap["A"]].argmax(-1)
    w = swap["weights"]
    for threshold in (0.70, 0.80):
        high = p.max(-1) >= threshold
        for j, model in enumerate(MODELS):
            for group, subset in (("own", high[:, j]), ("common", high.all(1))):
                for name, cls in group_labels(p[:, j].argmax(-1)):
                    keep = cls & subset
                    mask = keep[rows]
                    table.append(
                        dict(
                            model=model,
                            threshold=threshold,
                            group=group,
                            original=name,
                            val_n=int(keep.sum()),
                            n=int(mask.sum()),
                            weight_share=w[mask].sum() / w.sum(),
                            ecr=mean(hit[mask, j], w[mask]),
                        )
                    )
    return table


def reconcile(reports, metrics, overall, swap):
    """Verify the five archived FER confusions and five M2 arms against signed summaries."""
    ext = reports / "m3_external_v2"
    path = "phase_one.json"
    check(ext / path, read(ext / "completion.json")["product_sha256"][path])
    reference = read(ext / path)["fer"]
    for model, values in metrics.items():
        require(
            values["confusion"] == reference[model]["confusion_matrix"],
            f"FER baseline changed for {model}",
        )
    require(
        round(metrics["scratch"]["accuracy"], 4) == 0.6491
        and round(metrics["scratch"]["macro_recall"], 4) == 0.6416,
        "Scratch FER rates changed",
    )
    folder = reports / "portrait_val384_swap224/evaluation"
    check(folder / "results.json", read(folder / "completion.json")["sha256"]["results.json"])
    ref = read(folder / "results.json")
    require(
        tuple(ref["classes"]) == CLASSES
        and ref["threshold"] == swap["threshold"].item()
        and ref["gallery"] == 105
        and ref["complete"],
        "Wrong evaluation reference",
    )
    for key, arm in overall.items():
        prior = ref["arms"][key]
        probs = swap["cosine"][np.arange(len(swap[key])), swap[key]]
        require(np.isfinite(probs).all() and prior["detected"] == 384, "Invalid identity data")
        arm["tar"] = mean(probs >= ref["threshold"], swap["weights"])
        arm["realigned_tar"] = prior["metrics"]["realigned_tar"]["mean"]
        for name, value in dict(
            top1=arm["top1"], tar=arm["tar"], scratch_macro=arm["macro"], **arm["ecr_by_model"]
        ).items():
            require(abs(value - prior["metrics"][name]["mean"]) < 1e-10, f"Changed {key} {name}")


def save_table(path, table):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


def run(reports, out):
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    fer, pins, swap, hashes = load_data(reports)
    f, p, q, rows = validate(fer, pins, swap)
    ledger(reports / "portrait_val384_swap224", pins, swap, rows)
    metrics, classes, calibration = fer_report(f, fer["labels"])
    overall, paired, attr, transitions = paired_report(p[rows], q, swap)
    check_baseline(overall, attr[0])
    reconcile(reports, metrics, overall, swap)
    info = dict(
        seals=SEALS,
        sources=hashes,
        classes=CLASSES,
        models=MODELS,
        fer=metrics,
        arms=overall,
        partition=attr[0],
        n_pins=len(p),
        n_subset=len(rows),
        n_fer=len(f),
        notes=[
            "Rates are proportions. Empty groups have blank rates.",
            "FER bins are [i/10,(i+1)/10), except bin_9 includes 1.",
            "Pins labels are identities. Agreement, ECR and coverage are not accuracy.",
            "Groups use original predictions. Margin refers to top-1 minus top-2.",
            "Attribution rates are within-group. Shares use full weight denominator.",
            "Coverage is post-hoc and is not an evaluated anonymous output.",
            "Gap contribution = (weight_share - 1/7) * (class_ecr - macro7).",
            "For models missing a class, macro7, gap and contributions are undefined.",
        ],
    )
    out.mkdir(parents=True, exist_ok=False)
    tables = dict(
        fer_classes=classes,
        fer_calibration=calibration,
        pins_original=pins_report(p),
        paired384=paired,
        attribution=attr,
        transitions=transitions,
        paired_intervals=paired_intervals(p[rows], q, swap),
        model_intervals=compare_models(p[rows], q, swap),
        confidence=confident(p, rows, q, swap),
        gap_by_class=gap_by_class(p[rows], q, swap),
    )
    for name, table in tables.items():
        save_table(out / (name + ".csv"), table)
    write(out / "summary.json", info)
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=Path("outputs/reports/val"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = run(args.reports, args.out)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Archive audit stopped: {exc}\n")
    print(args.out / "summary.json")
    print("A", result["arms"]["A"])
