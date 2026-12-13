"""Check the same cGAN PNGs with five frozen FER models and Py-Feat AU/VA heads.

Run in a separate process with the external evaluator environment from stage.sh.
Requires the paired scratch comparison for the requested split to have passed.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch

from facial_recog.cli.eval_joint import _eligible_records
from facial_recog.core.config import load_runtime_config
from facial_recog.evaluation.external_metrics import agreement
from facial_recog.evaluation.external_models import AUS, CLASSES, build_evaluator, digest
from facial_recog.models.anonymizer.au import AU_ORDER
from scripts.eval import cgan_expression_scale as scale
from scripts.eval.external import run

EVALUATORS = ("scratch", "pretrained", "emotieff", "poster", "pyfeat")


def frozen_config():
    accepted = run.read(run.REPORT / "completion.json")
    inventory = run.REPORT / "assets.json"
    if digest(inventory) != accepted["lock"]:
        raise ValueError("External validation inventory changed")
    hashes = run.read(inventory)["files"]
    files = [
        run.CONFIG, Path("data/processed/pins/splits.csv"),
        Path("src/facial_recog/evaluation/external_models.py"),
        Path("src/facial_recog/datasets/transforms.py"),
        *(Path(p) for p in hashes if "/m3_external_assets/vendor_v2/" in p),
    ]
    for path in files:
        if digest(path) != hashes[str(path)]:
            raise ValueError(f"Frozen evaluation asset changed: {path}")
    config = load_runtime_config(run.CONFIG, "external_eval")
    if set(config["evaluators"]) != set(EVALUATORS):
        raise ValueError("Unexpected evaluator set")
    return config, accepted


def check_archive(data, paths, labels, boxes, scratch):
    for key, expected in (("paths", paths), ("labels", labels), ("boxes", boxes),
                          ("scratch_fer", scratch)):
        np.testing.assert_array_equal(data[key], expected)
    for name in EVALUATORS:
        p = data[name + "_fer"]
        if p.shape != (len(paths), 7) or not np.isfinite(p).all() or p.min() < 0:
            raise ValueError(f"Invalid probabilities from {name}")
        np.testing.assert_allclose(p.sum(1), 1, rtol=0, atol=1e-5)
    for key, width in (("pyfeat_au", len(AUS)), ("pyfeat_va", 2)):
        if data[key].shape != (len(paths), width) or not np.isfinite(data[key]).all():
            raise ValueError(f"Invalid {key}")


def replay_val(key, current, accepted):
    filename = f"predictions/{key}.npz"
    path = run.REPORT / filename
    if digest(path) != accepted["product_sha256"][filename]:
        raise ValueError(f"Historical predictions changed: {key}")
    with np.load(path) as old:
        for field in current.keys() - {"lock"}:
            np.testing.assert_array_equal(old[field], current[field])


def compare(original, before, after):
    labels = original["labels"]
    scores = {}
    for name in EVALUATORS:
        key = name + "_fer"
        scores[name] = scale.compare_expressions(original[key], before[key], after[key], labels)
    shared = [AUS.index(f"AU{i:02d}") for i in AU_ORDER]
    for metric, key, indices in (
        ("au20_mae", "pyfeat_au", slice(None)),
        ("au12_mae", "pyfeat_au", shared),
        ("valence_mae", "pyfeat_va", [0]),
        ("arousal_mae", "pyfeat_va", [1]),
    ):
        errors = [np.abs(data[key] - original[key])[:, indices].mean(1) for data in (before, after)]
        scores[metric] = scale.compare_means(*errors, labels)
    return scores


def prediction_lock(inventory, sources):
    """Bind the ordered final files to the accepted external evaluation inventory."""
    lock = hashlib.sha256(inventory.encode())
    for source in sources:
        lock.update(digest(source).encode())
    return lock.hexdigest()


def evaluate(split, variant):
    labels = scale.labels_for(variant)
    torch.set_num_threads(1)
    cv2.setNumThreads(0)
    images, reports = scale.locations(split, variant=variant)
    output = reports / "external"
    destination = output / "comparison.json"
    if destination.exists():
        raise FileExistsError(destination)
    reference = run.read(reports / "comparison.json")
    if (
        reference["split"] != split or reference["evaluator_sha256"] != scale.FROZEN
        or reference["candidate"] != labels[-1]
    ):
        raise ValueError("Scratch evaluation protocol changed")
    au, ids = scale.audit_pairing(split, images, reports, variant)
    cfg, accepted = frozen_config()
    data = load_runtime_config(scale.TEMPLATE[split], "joint_eval")["data"]
    geo = Path(data["geometry_root"])
    records, _ = _eligible_records(Path(data["manifest"]), geo, split, "skip", None)
    models = {k: build_evaluator(k, cfg["evaluators"][k]) for k in EVALUATORS}
    files = {}

    def predict(key, dataset, sources):
        lock = prediction_lock(accepted["lock"], sources)
        result = run.shard(key, dataset, models, cfg, lock, report_dir=output)
        files[key] = digest(output / "predictions" / f"{key}.npz")
        if split == "val" and (key == "pins_val" or key.startswith("v6_best__")):
            replay_val(key, result, accepted)
        return result

    original = run.Faces(records, data["original_root"], geometry=geo)
    orig = predict(f"pins_{split}", original, (
        path for r in records
        for path in (original.root / r.path, geo / Path(r.path).with_suffix(".npz"))
    ))
    predictions = {}
    for label in labels:
        archive = reports / "joint" / f"{label}.npz"
        if digest(archive) != reference["arrays_sha256"][label]:
            raise ValueError(f"Joint predictions have changed for {label}")
        with np.load(archive) as joint:
            check_archive(orig, au["paths"], ids, orig["boxes"], joint["original_probabilities"])
            for level in scale.RUNS:
                folder = images / label / level
                dataset = run.Faces(
                    records, folder, geometry=geo, boxes=orig["boxes"], anonymous=True
                )
                sources = [folder / "manifest.json"]
                sources.extend(folder / Path(r.path).with_suffix(".png") for r in records)
                values = predict(f"{label}__{level}", dataset, sources)
                check_archive(
                    values, au["paths"], ids, orig["boxes"], joint[level + "_probabilities"]
                )
                predictions[label, level] = values
    prior = scale.prior_validation_runs(split, variant)
    for label, folder in prior.items():
        previous = run.read(folder / "external/comparison.json")
        if previous["split"] != split or previous["accepted_inventory"] != accepted["lock"]:
            raise ValueError("Prior external validation inventory differs")
        archived = run.read(folder / "comparison.json")
        joint = scale.verified_archive(
            folder / "joint" / f"{label}.npz", archived["arrays_sha256"][label]
        )
        for level in scale.RUNS:
            key = f"{label}__{level}"
            values = scale.verified_archive(
                folder / "external/predictions" / f"{key}.npz", previous["arrays_sha256"][key]
            )
            check_archive(values, au["paths"], ids, orig["boxes"], joint[level + "_probabilities"])
            predictions[label, level] = values
    comparisons = {}
    for label in (*labels[:-1], *prior):
        comparisons[label] = {}
        for level in scale.RUNS:
            result = compare(orig, predictions[label, level], predictions[labels[-1], level])
            for metric in ("ecr", "macro_ecr", "non_neutral_ecr"):
                if result["scratch"][metric] != reference["comparisons"][label][level][metric]:
                    raise ValueError(f"Scratch paired score differs for {label}/{level}")
            comparisons[label][level] = result
    run.save(destination, dict(
        split=split, samples=len(ids), identities=len(np.unique(ids)), classes=CLASSES,
        candidate=labels[-1],
        accepted_inventory=accepted["lock"], arrays_sha256=files, comparisons=comparisons,
        common_aus=AU_ORDER, seed=42, draws=5000, commit=scale.paired.git_commit(Path.cwd()),
    ))
    print("EXTERNAL_OK", split, len(ids), flush=True)


def strong_diagnostics(original, anonymous, cosine, hits, threshold):
    """Same-image outcomes, identity heterogeneity and chance-adjusted agreement."""
    labels = original["labels"]
    if (
        hits.shape != (len(labels),) or hits.dtype != np.bool_
        or cosine.shape != hits.shape or not np.isfinite(cosine).all()
        or not np.isfinite(threshold)
    ):
        raise ValueError("Invalid per-image privacy predictions")
    source = original["scratch_fer"].argmax(1)
    same = source == anonymous["scratch_fer"].argmax(1)
    verified = cosine >= threshold
    overlap = same & ~verified & ~hits
    _, groups = np.unique(labels, return_inverse=True)
    rates = np.bincount(groups, weights=verified) / np.bincount(groups)
    kappa = {}
    support = np.zeros(len(labels), dtype=int)
    for name in EVALUATORS:
        key = name + "_fer"
        kappa[name] = agreement(original[key], anonymous[key])["kappa"]
        support += original[key].argmax(1) == source
    # Select once by the original image only. Never compare to a majority label.
    mask = support >= 4
    return dict(
        count=int(overlap.sum()), rate=float(overlap.mean()), kappa=kappa,
        identity_tar=dict(mean=float(rates.mean()), median=float(np.median(rates)),
                          p90=float(np.quantile(rates, 0.9)), maximum=float(rates.max()),
                          above_half=int((rates > 0.5).sum())),
        original_agreement=dict(samples=int(mask.sum()), coverage=float(mask.mean()),
                                counts=np.bincount(source[mask], minlength=7).tolist(),
                                scratch_ecr=float(same[mask].mean()) if mask.any() else None),
    ), overlap


def diagnose(split, variant):
    """Read verified archives only. The three-way intersection is supplementary."""
    labels = scale.labels_for(variant)
    _, reports = scale.locations(split, variant=variant)
    destination = reports / "external/strong_diagnostics.json"
    if destination.exists():
        raise FileExistsError(destination)
    reference = run.read(reports / "comparison.json")
    ext = run.read(reports / "external/comparison.json")
    if (
        reference["candidate"] != labels[-1] or reference["evaluator_sha256"] != scale.FROZEN
        or not reference["reference_replayed"] or ext["classes"] != list(CLASSES)
        or any(d["split"] != split or d["samples"] != scale.PINS_COUNTS[split][0]
               for d in (reference, ext))
    ):
        raise ValueError("Mismatched evaluation protocol")

    def archived(key):
        return scale.verified_archive(
            reports / "external/predictions" / f"{key}.npz", ext["arrays_sha256"][key]
        )

    original = archived(f"pins_{split}")
    threshold = reference["threshold"]
    results, events = {}, {}
    for label in labels:
        a = scale.verified_archive(
            reports / "joint" / f"{label}.npz", reference["arrays_sha256"][label]
        )
        check_archive(original, a["paths"], a["labels"], original["boxes"],
                      a["original_probabilities"])
        anon = archived(label + "__cgan_alpha1")
        check_archive(anon, a["paths"], a["labels"], original["boxes"],
                      a["cgan_alpha1_probabilities"])
        results[label], events[label] = strong_diagnostics(
            original, anon, a["cgan_alpha1_cosine"], a["cgan_alpha1_top1_hits"], threshold
        )
    comparisons = {
        key: scale.compare_means(events[key], events[labels[-1]], original["labels"])
        for key in labels[:-1]
    }
    run.save(destination, dict(
        split=split, alpha=1.0, candidate=labels[-1], threshold=threshold, classes=CLASSES,
        event="scratch expression unchanged, M1 rejected, M1 Top-1 incorrect",
        results=results, comparisons=comparisons, commit=scale.paired.git_commit(Path.cwd()),
        source_reports={key: digest(reports / key)
                        for key in ("comparison.json", "external/comparison.json")},
    ))
    print("DIAGNOSTICS_OK", split, labels[-1], comparisons, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument(
        "--variant", choices=scale.paired.EXPRESSION_VARIANTS, default=scale.DEFAULT
    )
    parser.add_argument("--diagnostics-only", action="store_true", help="Reuse scored archives")
    args = parser.parse_args()
    action = diagnose if args.diagnostics_only else evaluate
    action(args.split, args.variant)
