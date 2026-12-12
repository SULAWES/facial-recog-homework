"""Optional, paired M3 sensitivity controls. Run from the ddf156e project root."""

import argparse
import io
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.eval.m3_reliability import m3_audit as audit
from scripts.eval.m3_reliability.m3_audit import check, read, write


def snapshot(root):
    fer, pins, swap, hashes = audit.load_data(root)
    _, p, q, rows = audit.validate(fer, pins, swap)
    totals, _, attr, _ = audit.paired_report(p[rows], q, swap)
    audit.check_baseline(totals, attr[0])
    items = audit.ledger(root / "portrait_val384_swap224", pins, swap, rows)
    return items, p[rows], q, swap, hashes


def images(item):
    from scripts.portrait_val.motion384 import checked_source
    from scripts.portrait_val.protocol import load_png

    rgb, _, _, box = checked_source(item)
    chosen = item["choices"]["A"]
    c = item["candidates"][chosen["column"]]
    return rgb, load_png(c["png"], chosen["sha256"]), tuple(map(int, box))


VARIANTS = ("identity", "jpeg95", "brightness_plus5", "translate_right2")


def change(rgb, name):
    """Each perturbation begins at the unchanged 256 canvas. The box stays fixed."""
    if name == "identity":
        return rgb
    if name == "brightness_plus5":
        return np.clip(np.rint(rgb.astype(float) * 1.05), 0, 255).astype(np.uint8)
    if name == "translate_right2":
        return np.pad(rgb, ((0, 0), (2, 0), (0, 0)), mode="reflect")[:, :-2].copy()
    if name == "jpeg95":
        data = io.BytesIO()
        Image.fromarray(rgb).save(data, format="JPEG", quality=95, subsampling=0)
        data.seek(0)
        with Image.open(data) as image:
            return np.asarray(image.convert("RGB")).copy()
    raise ValueError(name)


def summarize(original, anon, perturbed, perturbed_a, weights, labels, name):
    """Compare each endpoint to itself, and compare the two endpoints under the same treatment."""
    y, z, t, u = [x.argmax(1) for x in (original, anon, perturbed, perturbed_a)]
    events = {
        "original_flip": t != y,
        "A_flip": u != z,
        "A_minus_original_flip": (u != z).astype(float) - (t != y),
        "base_ecr": y == z,
        "same_treatment_ecr": t == u,
        "delta_ecr": (t == u).astype(float) - (y == z),
        "retention_flip": (t == u) != (y == z),
        "both_label_stable": (t == y) & (u == z),
        "original_tv": np.abs(original - perturbed).sum(1) / 2,
        "A_tv": np.abs(anon - perturbed_a).sum(1) / 2,
    }
    margin = np.diff(np.sort(original, axis=1)[:, -2:], axis=1)[:, 0]
    masks = list(audit.group_labels(y)) + [
        ("margin_lt10", margin < 0.1),
        ("margin_10to30", (margin >= 0.1) & (margin < 0.3)),
        ("margin_ge30", margin >= 0.3),
    ]
    shares = {label: weights[mask].sum() / weights.sum() for label, mask in masks}
    table = audit.clustered_rates(events, masks, weights, labels)
    for row in table:
        label = row.pop("original")
        row.update(
            variant=name,
            original_stratum=label,
            ids=row.pop("identities"),
            weight_share=shares[label],
        )
    return table


def fixed_macro(original, anon, perturbed, perturbed_a, weights, labels, name):
    """Average seven paired ECR changes, fixing class membership before treatment."""
    y, z, t, u = [x.argmax(1) for x in (original, anon, perturbed, perturbed_a)]
    boot = audit.Paired(labels, weights)
    delta = (t == u).astype(float) - (y == z)
    draws = np.mean([boot.ratio(delta, y == k) for k in range(7)], axis=0)
    stats = audit.estimate(draws)
    lo, hi = stats["ci95"] or (None, None)
    return dict(
        variant=name, delta=stats["mean"], low=lo, high=hi, valid_draws=stats["valid_draws"]
    )


def stable_groups(stable, y, q, swap):
    """Stratify the frozen outcomes using only original-side perturbations."""
    events = audit.outcomes(y, q, swap)
    w = swap["weights"]
    table = []
    for name, group in (("stable", stable), ("any_flip", ~stable)):
        for label, cls in audit.group_labels(y):
            mask = group & cls
            row = dict(
                group=name,
                original=label,
                n=int(mask.sum()),
                weight_share=w[mask].sum() / w.sum(),
                within_class=audit.ratio(w[mask].sum(), w[cls].sum()),
            )
            for event, occurred in events.items():
                row[event + "_n"] = int((mask & occurred).sum())
                row[event + "_rate"] = audit.mean(occurred[mask], w[mask])
            table.append(row)
    return table


def run(root, out):
    import torch

    from facial_recog.core.config import load_runtime_config
    from facial_recog.evaluation.external_models import CLASSES, build_evaluator

    audit.require(not out.exists(), f"Output exists: {out}")
    items, raw, candidates, swap, hashes = snapshot(root)
    p = raw[:, 0]
    q = candidates[np.arange(len(items)), swap["A"], 0]
    weights, ids = swap["weights"], swap["labels"]
    stable = np.ones(len(items), bool)
    cfg_path = Path("configs/eval/external_val.yaml")
    ext = root / "m3_external_v2"
    check(ext / "assets.json", read(ext / "completion.json")["lock"])
    assets = read(ext / "assets.json")
    check(cfg_path, assets["files"][str(cfg_path)])
    spec = load_runtime_config(str(cfg_path), "external_eval")["evaluators"]["scratch"]
    for k in ("checkpoint", "config"):
        check(Path(spec[k]), assets["files"][spec[k]])
    audit.require(
        tuple(CLASSES) == audit.CLASSES == tuple(assets["classes"]), "Class order changed"
    )
    torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(2)
    net = build_evaluator("scratch", spec)
    size = int(spec["batch_size"])
    frames = [images(t) for t in items]

    def predict(side, variant):
        batches = []
        for i in range(0, len(frames), size):
            batch = [(change(f[side], variant), f[2]) for f in frames[i : i + size]]
            batches.append(net.predict(batch)["fer"])
        return audit.probabilities(np.concatenate(batches), (len(frames),))

    report = dict(
        hashes=hashes,
        model="scratch",
        checkpoint=spec["sha256"],
        seed=42,
        bootstrap_identities=5000,
        labels="fixed by original predictions",
        note="Paired stability, not accuracy. No M1/M2 rerun. Rates in [0,1], differences signed.",
    )
    out.mkdir(parents=True, exist_ok=False)
    stats = []
    macro = []
    for variant in VARIANTS:
        x, y = predict(0, variant), predict(1, variant)
        if variant == "identity":
            for key, new, ref in [("pins", x, p), ("A", y, q)]:
                report[key] = dict(
                    top1_changes=int((ref.argmax(1) != new.argmax(1)).sum()),
                    max_abs_difference=float(np.abs(new - ref).max()),
                )
            write(out / "replay.json", report)
            audit.require(
                not any(report[k]["top1_changes"] for k in ("pins", "A")),
                "Replay Top-1 changed. Inspect replay.json, preprocessing and numerical precision.",
            )
            # Treat the just-replayed unmodified batches as the matched numerical controls.
            p, q = x, y
        stats.extend(summarize(p, q, x, y, weights, ids, variant))
        macro.append(fixed_macro(p, q, x, y, weights, ids, variant))
        print("Finished", variant)
        stable &= x.argmax(1) == p.argmax(1)
    audit.save_table(out / "stability.csv", stats)
    audit.save_table(out / "fixed_macro.csv", macro)
    audit.save_table(
        out / "stable_attribution.csv", stable_groups(stable, p.argmax(1), candidates, swap)
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reports", type=Path, default=Path("outputs/reports/val"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    run(args.reports, args.out)
