"""Freeze the stratified Val subset before generation, then score all five paired endpoints."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
from pathlib import Path

import cv2
import numpy as np
import torch
from controlnet_organs512 import BASE_CONFIG, HISTORY, NEW_CONFIG, RUN, check_pair
from run import CONFIG, Faces, atomic, read, save, shard

from facial_recog.cli.eval_joint import _eligible_records, _validate_run
from facial_recog.core.config import load_runtime_config
from facial_recog.datasets.manifest import selected_indices
from facial_recog.evaluation.external_models import build_evaluator, digest
from facial_recog.models.anonymizer.controlnet import strength_run_name

JOINT = Path("configs/eval/joint_controlnet_organs512_subset384.yaml")
REPORT = Path("outputs/reports/val/controlnet_organs512_subset384")
SELECTION = REPORT / "selection.json"
ORIGINAL = HISTORY / "predictions/pins_val.npz"
STRENGTHS = (0.9, 0.95, 1.0)
QUOTAS = (57, 83, 96, 148)


def select_strata(labels):
    # Rarity is the least frequent predicted class assigned by any of the five evaluators.
    support = np.stack([np.bincount(y, minlength=7)[y] for y in labels])
    strata = np.digitize(support.min(axis=0), [51, 151, 401])
    rng = np.random.default_rng(42)
    indices = np.sort(
        np.concatenate(
            [
                rng.choice(np.flatnonzero(strata == h), k, replace=False)
                for h, k in enumerate(QUOTAS)
            ]
        )
    )
    return strata, indices


def metrics(original, anonymous, cosines, threshold, weights):
    if not np.isfinite(cosines).all() or cosines.shape != weights.shape:
        raise ValueError("Invalid paired identity scores")
    row = {"tar": float(np.average(cosines >= threshold, weights=weights))}
    for name, y in original.items():
        den = np.bincount(y, weights=weights, minlength=7)
        if np.any(den == 0):
            raise ValueError(f"Missing original expression class for {name}")
        same = anonymous[name + "_fer"].argmax(axis=1) == y
        row[name] = float((np.bincount(y, weights=weights * same, minlength=7) / den).mean())
    return row


def main(stage):
    cfg = load_runtime_config(CONFIG, "external_eval")
    old, full, new = [
        load_runtime_config(p, "joint_eval") for p in (BASE_CONFIG, NEW_CONFIG, JOINT)
    ]
    for key in ("data", "models", "privacy", "utility"):
        if old[key] != full[key] or full[key] != new[key]:
            raise ValueError(f"Different evaluation protocol: {key}")
    geometry = Path(new["data"]["geometry_root"])
    records, _ = _eligible_records(Path(new["data"]["manifest"]), geometry, "val", "skip", None)
    paths = [r.path for r in records]
    accepted = read(HISTORY / "completion.json")
    if digest(ORIGINAL) != accepted["product_sha256"]["predictions/pins_val.npz"]:
        raise ValueError("Original predictions changed")
    with np.load(ORIGINAL) as original:
        np.testing.assert_array_equal(original["paths"], paths)
        np.testing.assert_array_equal(original["labels"], [r.label for r in records])
        labels = {n: original[n + "_fer"].argmax(axis=1) for n in cfg["evaluators"]}
        boxes = original["boxes"]
    strata, ix = select_strata(list(labels.values()))
    sizes = np.bincount(strata)
    if sizes.tolist() != [118, 474, 651, 1361]:
        raise ValueError("Frozen Val strata changed")
    labels = {n: y[ix] for n, y in labels.items()}
    supports = {n: np.bincount(y, minlength=7).tolist() for n, y in labels.items()}
    if min(min(v) for v in supports.values()) == 0:
        raise ValueError("Missing predicted class in selection")
    weights = sizes[strata[ix]] / np.array(QUOTAS)[strata[ix]]
    manifests = [read(Path(c["anonymized"]["root"]) / RUN / "manifest.json") for c in (old, full)]
    check_pair(*manifests, paths)
    reference = manifests[1]
    if (
        reference["seed"] != 42
        or reference["seed_policy"] != "seed_plus_geometry_valid_manifest_index"
    ):
        raise ValueError("Unsupported reference generation seeds")
    selection = dict(
        population=len(records),
        sample_size=len(ix),
        sampling_seed=42,
        stratum_sizes=sizes.tolist(),
        quotas=list(QUOTAS),
        class_supports=supports,
        identities=len({records[i].label for i in ix}),
        original_sha256=digest(ORIGINAL),
        items=[
            dict(
                full_index=int(i),
                input=paths[i],
                seed=42 + int(i),
                stratum=int(strata[i]),
                weight=float(w),
            )
            for i, w in zip(ix, weights, strict=True)
        ],
    )
    if stage == "select":
        save(SELECTION, selection)
        print("Selected", len(ix), "identities", selection["identities"], "supports", supports)
        return
    if read(SELECTION) != selection or selected_indices(SELECTION, records) != ix.tolist():
        raise ValueError("Stored subset differs from deterministic selection")
    records = [records[i] for i in ix]
    joint_paths = [Path(c["output"]["report"]) for c in (old, full, new)]
    calibration = read(joint_paths[0])["far_calibration"]
    if any(read(path)["far_calibration"] != calibration for path in joint_paths[1:]):
        raise ValueError("Different full-Val FAR calibration")
    threshold = calibration["threshold"]
    frozen = [
        HISTORY / f"predictions/cfg4p5__{RUN}.npz",
        joint_paths[1].parent / "predictions/organs512.npz",
    ]
    if digest(frozen[0]) != accepted["product_sha256"][str(frozen[0].relative_to(HISTORY))]:
        raise ValueError("Frozen CFG4.5 probabilities changed")
    inventory = HISTORY / "assets.json"
    if digest(inventory) != accepted["lock"]:
        raise ValueError("Frozen M1 inventory changed")
    m1 = new["models"]["identity"]["checkpoint"]
    if digest(m1) != read(inventory)["files"][m1]:
        raise ValueError("Frozen identity checkpoint changed")
    rows = {}
    for title, joint, pred in zip(("256/0.80", "512/0.80"), joint_paths[:2], frozen, strict=True):
        with np.load(joint.with_suffix(".npz")) as j, np.load(pred) as f:
            for archive in (j, f):
                np.testing.assert_array_equal(archive["paths"], paths)
                np.testing.assert_array_equal(archive["labels"][ix], [r.label for r in records])
            scores = {n + "_fer": f[n + "_fer"][ix] for n in labels}
            rows[title] = metrics(labels, scores, j[RUN + "_cosine"][ix], threshold, weights)
    cv2.setNumThreads(0)
    torch.set_num_threads(1)
    models = {n: build_evaluator(n, s) for n, s in cfg["evaluators"].items()}
    with np.load(joint_paths[2].with_suffix(".npz")) as joint:
        np.testing.assert_array_equal(joint["paths"], [r.path for r in records])
        np.testing.assert_array_equal(joint["labels"], [r.label for r in records])
        np.testing.assert_array_equal(joint["original_probabilities"].argmax(1), labels["scratch"])
        for strength in STRENGTHS:
            run = strength_run_name(strength)
            folder = Path(new["anonymized"]["root"]) / run
            manifest = _validate_run(
                folder, records, require_exact_subset=True, canvas_size=(256, 256)
            )
            for key in (
                "checkpoint",
                "checkpoint_epoch",
                "pretrained_model_path",
                "prompt",
                "negative_prompt",
                "seed",
                "seed_policy",
                "guidance_scale",
                "num_inference_steps",
                "scheduler",
                "generation_batch_size",
                "config_sha256",
                "control_guidance_end",
                "diffusion_size",
                "condition_mode",
                "composition",
                "precision",
                "eta",
                "controlnet_conditioning_scale",
            ):
                if manifest[key] != reference[key]:
                    raise ValueError(f"{run} differs from the 512 reference at {key}")
            if manifest["strength"] != strength or manifest["effective_num_inference_steps"] != int(
                20 * strength
            ):
                raise ValueError(f"Wrong sampling strength: {run}")
            pngs = {f.relative_to(folder).as_posix() for f in folder.rglob("*.png")}
            if pngs != {Path(r.path).with_suffix(".png").as_posix() for r in records}:
                raise ValueError(f"Incomplete PNG coverage in {run}")
            lock = hashlib.sha256()
            lock.update(digest(SELECTION).encode())
            lock.update(digest(folder / "manifest.json").encode())
            for item, expected in zip(manifest["items"], selection["items"], strict=True):
                if any(item[k] != expected[k] for k in ("input", "seed", "full_index")):
                    raise ValueError(f"Different image or seed: {run}")
                lock.update(digest(folder / Path(item["input"]).with_suffix(".png")).encode())
            data = Faces(records, folder, geometry=geometry, boxes=boxes[ix], anonymous=True)
            scores = shard(run, data, models, cfg, lock.hexdigest(), report_dir=REPORT)
            np.testing.assert_array_equal(
                scores["scratch_fer"].argmax(1), joint[run + "_probabilities"].argmax(1)
            )
            rows[f"512/{strength:.2f}"] = metrics(
                labels, scores, joint[run + "_cosine"], threshold, weights
            )
    table = io.StringIO()
    writer = csv.DictWriter(table, fieldnames=["endpoint", "tar", *labels])
    writer.writeheader()
    writer.writerows(dict(endpoint=k, **v) for k, v in rows.items())
    atomic(REPORT / "weighted.csv", lambda f: f.write(table.getvalue().encode()))
    save(
        REPORT / "weighted.json",
        dict(
            selection_sha256=digest(SELECTION),
            samples=len(ix),
            far_threshold=threshold,
            identities=selection["identities"],
            rows=rows,
        ),
    )
    print(table.getvalue())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "score"))
    main(parser.parse_args().stage)
