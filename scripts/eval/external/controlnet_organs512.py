"""Score the 512 best against the accepted CFG4.5 Val predictions in manifest order."""

from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch
from paired_audit import interval, macro_draws
from run import CONFIG, Faces, read, save, shard

from facial_recog.cli.eval_joint import _eligible_records, _validate_run
from facial_recog.core.config import load_runtime_config
from facial_recog.evaluation.external_metrics import cluster_interval
from facial_recog.evaluation.external_models import build_evaluator, digest
from facial_recog.evaluation.utility import expression_consistency

HISTORY = Path("outputs/reports/val/m3_external_v2")
RUN = "controlnet_strength0p8"
BASE_CONFIG = Path("configs/eval/joint_controlnet_sampling_cfg4p5.yaml")
NEW_CONFIG = Path("configs/eval/joint_controlnet_organs512.yaml")


def check_pair(old, new, paths):
    for key in (
        "split",
        "seed",
        "seed_policy",
        "generation_batch_size",
        "scheduler",
        "num_inference_steps",
        "effective_num_inference_steps",
        "eta",
        "guidance_scale",
        "strength",
        "control_guidance_start",
        "control_guidance_end",
        "controlnet_conditioning_scale",
        "prompt",
        "negative_prompt",
        "pretrained_model_path",
        "precision",
        "canvas_size",
        "input_manifest",
    ):
        if old[key] != new[key]:
            raise ValueError(f"Different paired sampling setting: {key}")
    for manifest in (old, new):
        if [item["input"] for item in manifest["items"]] != paths:
            raise ValueError("Sample order differs; seed + manifest index no longer pairs images")
        if any(
            item["status"] != "ok"
            or item["mask_source"] != "cached_inner_face_mask"
            or item["output"] != Path(item["input"]).with_suffix(".png").as_posix()
            for item in manifest["items"]
        ):
            raise ValueError("Failed sample, mask or PNG mapping mismatch")
    for key in ("mask_feather_radius", "align_color"):
        if old["composition"][key] != new["composition"][key]:
            raise ValueError(f"Different mask composition: {key}")
    if (old["diffusion_size"], new["diffusion_size"], new["condition_mode"]) != (
        [256, 256],
        [512, 512],
        "organs",
    ):
        raise ValueError("Unexpected diffusion resolution or condition mode")


def score():
    torch.set_num_threads(1)
    cv2.setNumThreads(0)
    old, new = [load_runtime_config(path, "joint_eval") for path in (BASE_CONFIG, NEW_CONFIG)]
    for key in ("data", "models", "privacy", "utility"):
        if old[key] != new[key]:
            raise ValueError(f"Paired joint configurations differ at {key}")
    data = new["data"]
    geometry = Path(data["geometry_root"])
    records, _ = _eligible_records(Path(data["manifest"]), geometry, "val", "skip", None)
    paths = [r.path for r in records]
    folders = [Path(c["anonymized"]["root"]) / RUN for c in (old, new)]
    manifests = [
        _validate_run(f, records, require_exact_subset=True, canvas_size=(256, 256))
        for f in folders
    ]
    check_pair(*manifests, paths)
    joint_files = [Path(c["output"]["report"]) for c in (old, new)]
    baseline, candidate = map(read, joint_files)
    if baseline["far_calibration"] != candidate["far_calibration"]:
        raise ValueError("M1 FAR calibration changed")
    threshold = baseline["far_calibration"]["threshold"]
    report_dir = joint_files[1].parent
    accepted = read(HISTORY / "completion.json")
    inventory = HISTORY / "assets.json"
    if digest(inventory) != accepted["lock"]:
        raise ValueError("Historical evaluation inventory changed")
    hashes = read(inventory)["files"]
    for f in (
        folders[0] / "manifest.json",
        joint_files[0],
        CONFIG,
        Path(old["models"]["identity"]["checkpoint"]),
    ):
        if digest(f) != hashes[str(f)]:
            raise ValueError(f"Changed frozen baseline asset: {f}")
    archive = joint_files[0].with_suffix(".npz")
    if digest(archive) != accepted["historical_archives"][str(archive)]:
        raise ValueError("Changed baseline joint predictions")
    orig_file = Path("predictions/pins_val.npz")
    baseline_file = Path(f"predictions/cfg4p5__{RUN}.npz")
    for f in (orig_file, baseline_file):
        if digest(HISTORY / f) != accepted["product_sha256"][f.as_posix()]:
            raise ValueError(f"Changed historical prediction archive: {f}")
    with np.load(HISTORY / orig_file) as orig, np.load(HISTORY / baseline_file) as ref:
        ids = np.array([r.label for r in records])
        for archive in (orig, ref):
            np.testing.assert_array_equal(archive["paths"], paths)
            np.testing.assert_array_equal(archive["labels"], ids)
        dataset = Faces(records, folders[1], geometry=geometry, boxes=orig["boxes"], anonymous=True)
        cfg = load_runtime_config(CONFIG, "external_eval")
        models = {n: build_evaluator(n, spec) for n, spec in cfg["evaluators"].items()}
        lock = hashlib.sha256()
        for f in (
            CONFIG,
            HISTORY / "completion.json",
            joint_files[1],
            folders[1] / "manifest.json",
            *(folders[1] / i["output"] for i in manifests[1]["items"]),
        ):
            lock.update(digest(f).encode())
        result = shard("organs512", dataset, models, cfg, lock.hexdigest(), report_dir=report_dir)
        _, groups = np.unique(ids, return_inverse=True)
        n = len(np.unique(groups))
        draws = np.random.default_rng(42).integers(n, size=(5000, n))
        weights = np.zeros((len(draws), n))
        np.add.at(weights, (np.arange(len(draws))[:, None], draws), 1)
        utility = {}
        for model in models:
            k = model + "_fer"
            original = orig[k]
            scores = [expression_consistency(original, a[k])["macro_ecr"] for a in (ref, result)]
            bootstrap = [macro_draws(original, a[k], groups, weights) for a in (ref, result)]
            utility[model] = dict(
                baseline=scores[0],
                organs512=scores[1],
                delta=scores[1] - scores[0],
                **interval(bootstrap[1] - bootstrap[0]),
            )
        with (
            np.load(joint_files[0].with_suffix(".npz")) as a,
            np.load(joint_files[1].with_suffix(".npz")) as b,
        ):
            for archive, external in ((a, ref), (b, result)):
                np.testing.assert_array_equal(archive["paths"], paths)
                np.testing.assert_array_equal(archive["labels"], ids)
                np.testing.assert_array_equal(
                    archive["original_probabilities"], orig["scratch_fer"]
                )
                np.testing.assert_array_equal(
                    archive[RUN + "_probabilities"], external["scratch_fer"]
                )
            np.testing.assert_array_equal(a["original_features"], b["original_features"])
            before, after = [
                (archive[RUN + "_cosine"] >= threshold).astype(float) for archive in (a, b)
            ]
        privacy = dict(
            baseline=before.mean(),
            organs512=after.mean(),
            delta=(after - before).mean(),
            ci95=cluster_interval(after - before, ids),
            threshold=threshold,
        )
    save(
        report_dir / "paired.json",
        dict(
            samples=len(paths),
            identities=n,
            seed=manifests[1]["seed"],
            lock=lock.hexdigest(),
            macro_ecr=utility,
            paired_tar=privacy,
        ),
    )


if __name__ == "__main__":
    score()
