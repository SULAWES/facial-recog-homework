"""Check privacy transfer after the fixed three-level Test comparison.

Buffalo S is absent from cGAN training, proxy selection and checkpoint selection.
Build a separate gallery from Pins Train and calibrate only on original Pins Val.
Only the paired scores and hit flags are serialized, never the new embeddings.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from facial_recog.cli.eval_joint import JointImageDataset, _eligible_records
from facial_recog.core.config import load_runtime_config
from facial_recog.evaluation.classification import verification_scores
from facial_recog.evaluation.external_models import digest
from facial_recog.evaluation.privacy import (
    calibrate_far_threshold,
    closed_set_hits,
    l2_normalize,
    paired_cosine,
    verification_at_threshold,
)
from scripts.eval import cgan_expression_scale as scale
from scripts.eval.external import run
from scripts.eval.external.cgan_expression_scale import prediction_lock

WEIGHTS = Path("/root/autodl-tmp/geoanon/selector/buffalo_s.onnx")
SHA256 = "9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f"


def load_model(path):
    if digest(path) != SHA256:
        raise ValueError("Buffalo S weights changed")
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    model = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    return model, ort.__version__


def extract(model, records, root, geometry, *, anonymous=False):
    # Reuse the formal 256px canvas and the original five-point transform.
    dataset = JointImageDataset(
        records, root, geometry, anonymized=anonymous, canvas_size=(256, 256),
        identity_size=112, identity_normalization="arcface", expression_size=48,
        clahe_clip_limit=2.0, clahe_tile_grid_size=(8, 8),
    )
    name = model.get_inputs()[0].name
    features = np.empty((len(records), 512), dtype=np.float32)
    for i, record in enumerate(records):
        image, _, label = dataset[i]
        output = model.run(None, {name: image[None].numpy()})[0]
        if label != record.label or output.shape != (1, 512) or not np.isfinite(output).all():
            raise ValueError("Invalid Buffalo S output or identity order")
        features[i] = output[0]
    print("EMBEDDED", records[0].split, root, len(records), flush=True)
    return l2_normalize(features)


def gallery_centers(features, labels):
    """Each Train image contributes one unit vector, regardless of embedding scale."""
    if len(features) != len(labels) or not np.isfinite(features).all():
        raise ValueError("Invalid gallery features")
    ids, indices = np.unique(labels, return_inverse=True)
    centers = np.zeros((len(ids), features.shape[1]))
    np.add.at(centers, indices, l2_normalize(features))
    return l2_normalize(centers), ids


def records_by_split(data):
    groups = {}
    used = set()
    for split, counts in {"train": (12280, 47), **scale.PINS_COUNTS}.items():
        rows, skipped = _eligible_records(
            Path(data["manifest"]), Path(data["geometry_root"]), split, "skip", None
        )
        paths = {r.path for r in rows}
        if (
            (len(rows), skipped) != counts or len(paths) != len(rows) or used & paths
            or {r.label for r in rows} != set(range(105)) or any(r.split != split for r in rows)
        ):
            raise ValueError(f"Changed Pins {split} subset")
        groups[split] = rows
        used.update(paths)
    return groups


def check_sources(folder, report, key, paths, lock_files):
    archive = scale.verified_archive(
        folder / "predictions" / f"{key}.npz", report["arrays_sha256"][key]
    )
    np.testing.assert_array_equal(archive["paths"], paths)
    if prediction_lock(report["accepted_inventory"], lock_files) != str(archive["lock"]):
        raise ValueError(f"Image or geometry changed since FER evaluation: {key}")


def verification_hits(original, anon, threshold, scratch_cosine, scratch_threshold):
    """Use each verifier's own cutoff. The union has no assumed nominal FAR."""
    cosine = paired_cosine(original, anon)
    if (
        scratch_cosine.shape != cosine.shape or not np.isfinite(scratch_cosine).all()
        or not np.isfinite(cosine).all() or not np.isfinite([threshold, scratch_threshold]).all()
    ):
        raise ValueError("Invalid cross-verifier scores or thresholds")
    accepted = cosine >= threshold
    return dict(cosine=cosine, tar=accepted,
                either_verified=accepted | (scratch_cosine >= scratch_threshold))


def evaluate(variant, weights):
    torch.set_num_threads(1)
    cv2.setNumThreads(0)
    images, reports = scale.locations("test", variant=variant)
    folder = reports / "external"
    destination, scores = folder / "buffalo_s.json", folder / "buffalo_s.npz"
    if destination.exists() or scores.exists():
        raise FileExistsError("Transfer audit already exists")
    models = scale.labels_for(variant)
    joint = run.read(reports / "comparison.json")
    fer = run.read(folder / "comparison.json")
    if (
        not joint["reference_replayed"] or joint["evaluator_sha256"] != scale.FROZEN
        or any(r["candidate"] != models[-1] or r["split"] != "test" for r in (joint, fer))
    ):
        raise ValueError("Expected the frozen Test comparison")
    arrays, ids = scale.audit_pairing("test", images, reports, variant)
    config = load_runtime_config(scale.TEMPLATE["test"], "joint_eval")["data"]
    geometry, root = Path(config["geometry_root"]), Path(config["original_root"])
    groups = records_by_split(config)
    paths = arrays["paths"]
    np.testing.assert_array_equal(paths, [r.path for r in groups["test"]])
    np.testing.assert_array_equal(ids, [r.label for r in groups["test"]])
    check_sources(folder, fer, "pins_test", paths, (
        file for p in paths for file in (root / p, geometry / Path(p).with_suffix(".npz"))
    ))
    for label in models:
        for level in scale.RUNS:
            base = images / label / level
            files = [base / "manifest.json", *(base / Path(p).with_suffix(".png") for p in paths)]
            check_sources(folder, fer, f"{label}__{level}", paths, files)

    encoder, version = load_model(weights)
    train = extract(encoder, groups["train"], root, geometry)
    gallery = gallery_centers(train, np.array([r.label for r in groups["train"]]))
    val = extract(encoder, groups["val"], root, geometry)
    pos, neg = verification_scores(val, [r.label for r in groups["val"]])
    threshold = calibrate_far_threshold(neg, far_target=0.01)
    original = extract(encoder, groups["test"], root, geometry)
    checks = {
        "val": verification_at_threshold(pos, neg, threshold),
        "test": verification_at_threshold(*verification_scores(original.copy(), ids), threshold),
        "test_closed_set": {
            k: float(v.mean()) for k, v in closed_set_hits(original, ids, *gallery).items()
        },
    }

    results, raw = {}, dict(paths=paths, labels=ids)
    for label in models:
        scratch = scale.verified_archive(
            reports / "joint" / f"{label}.npz", joint["arrays_sha256"][label]
        )
        np.testing.assert_array_equal(scratch["paths"], paths)
        np.testing.assert_array_equal(scratch["labels"], ids)
        for level in scale.RUNS:
            anon = extract(
                encoder, groups["test"], images / label / level, geometry, anonymous=True
            )
            values = verification_hits(
                original, anon, threshold, scratch[level + "_cosine"], joint["threshold"]
            )
            values.update(closed_set_hits(anon, ids, *gallery))
            results[label, level] = values
            raw.update({f"{label}__{level}__{key}": v for key, v in values.items()})
    comparisons = {
        label: {level: {
            key: scale.compare_means(values, results[models[-1], level][key], ids)
            for key, values in results[label, level].items()
        } for level in scale.RUNS}
        for label in models[:-1]
    }
    run.atomic(scores, lambda f: np.savez_compressed(f, **raw))
    run.save(destination, dict(
        split="test", candidate=models[-1], commit=scale.paired.git_commit(Path.cwd()),
        weights_sha256=SHA256, runtime=version, manifest_sha256=digest(config["manifest"]),
        inputs={p: digest(reports / p) for p in ("comparison.json", "external/comparison.json")},
        counts={k: len(v) for k, v in groups.items()}, gallery="normalized Train class means",
        calibration="Val originals, 50000 negative pairs, seed 20261202, FAR 1%",
        original=checks, scratch_threshold=joint["threshold"], arrays_sha256=digest(scores),
        comparisons=comparisons, draws=5000, seed=42,
    ))
    print("TRANSFER_OK", checks, comparisons["v6_best"]["cgan_alpha1"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=scale.paired.EXPRESSION_VARIANTS, required=True)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    args = parser.parse_args()
    evaluate(args.variant, args.weights)
