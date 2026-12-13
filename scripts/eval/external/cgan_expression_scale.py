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
        lock = hashlib.sha256(accepted["lock"].encode())
        for source in sources:
            lock.update(digest(source).encode())
        result = run.shard(key, dataset, models, cfg, lock.hexdigest(), report_dir=output)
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument(
        "--variant", choices=scale.paired.EXPRESSION_VARIANTS, default=scale.DEFAULT
    )
    args = parser.parse_args()
    evaluate(args.split, args.variant)
