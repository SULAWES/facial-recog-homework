"""Freeze and audit ControlNet Pins Val baseline and the 0.05 strength sweep."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image

from facial_recog.cli.eval_au import file_sha256
from facial_recog.core.config import load_runtime_config
from facial_recog.core.utils import write_json
from facial_recog.datasets.manifest import read_manifest
from facial_recog.evaluation.joint import monotonic_decrease_summary
from facial_recog.models.anonymizer.controlnet import strength_run_name

REPORT_ROOT = Path("outputs/reports/val/controlnet_v1")
IMAGE_ROOT = Path("outputs/val/anonymized/controlnet_v1")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(root, path):
    return json.loads((root / path).read_text())


def now():
    return datetime.now(ZoneInfo("Asia/Singapore")).isoformat()


def png_fingerprint(folder):
    digest = hashlib.sha256()
    for path in sorted(folder.rglob("*.png"), key=lambda p: p.relative_to(folder).as_posix()):
        digest.update(path.relative_to(folder).as_posix().encode())
        digest.update(file_sha256(path).encode())
    return digest.hexdigest()


def resume(root):
    target = root / REPORT_ROOT / "scope_preflight.json"
    require(not target.exists(), "Scope resumption already recorded")
    frozen = read(root, REPORT_ROOT / "preflight.json")
    for name, digest in frozen["frozen_files"].items():
        require(file_sha256(root / name) == digest, f"Frozen asset changed: {name}")
    amendment = read(root, REPORT_ROOT / "scope_amendment.json")
    require(amendment["dense_strengths"] == [i / 20 for i in range(12, 20)],
            "Unexpected amended strength grid")
    records(root)
    for item in amendment["completed_runs"]:
        folder = root / IMAGE_ROOT / item["run"]
        require(file_sha256(folder / "manifest.json") == item["manifest_sha256"]
                and png_fingerprint(folder) == item["png_set_sha256"],
                "Completed baseline changed during scope adjustment")
    names = [str(REPORT_ROOT / "scope_amendment.json"),
             "configs/eval/joint_controlnet_val_dense_band.yaml",
             "configs/eval/quality_controlnet_val_dense_band.yaml"]
    write_json(target, dict(status="frozen", resumed_at=now(),
                            commit=subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                           cwd=root, text=True).strip(),
                            frozen_files={n: file_sha256(root / n) for n in names},
                            preserved_complete_runs=len(amendment["completed_runs"])))
    print("CONTROLNET_VAL_SCOPE_RESUME_OK", flush=True)


def records(root):
    manifest = root / "data/processed/pins/splits.csv"
    selected = read_manifest(manifest, "val")
    valid = [r for r in selected if (
        root / "data/processed/pins/geometry" / Path(r.path).with_suffix(".npz")).is_file()]
    require(len(selected) == 2616 and len(valid) == 2604, "Pins Val subset changed")
    paths = [r.path for r in valid]
    require(len(set(paths)) == len(paths), "Duplicate sample paths")
    for split in ("train", "test"):
        require(not set(paths).intersection(r.path for r in read_manifest(manifest, split)),
                "Val overlaps another split")
    cgan = read(root, "outputs/reports/val/cgan_preflight.json")
    require(hashlib.sha256("\n".join(paths).encode()).hexdigest() == cgan["paths_sha256"],
            "Sample order differs from cGAN Val")
    return valid


def preflight(root):
    target = root / REPORT_ROOT / "preflight.json"
    require(not target.exists() and not (root / IMAGE_ROOT).exists(),
            "ControlNet Val outputs already exist")
    selected = records(root)
    baseline = load_runtime_config(root / "configs/eval/joint_controlnet_val_baseline.yaml",
                                   "joint_eval")
    cgan = load_runtime_config(root / "configs/eval/joint_val_v6_best.yaml", "joint_eval")
    for key in ("data", "models", "privacy", "utility"):
        require(baseline[key] == cgan[key], f"cGAN protocol differs: {key}")
    previous = read(root, "outputs/reports/val/cgan_preflight.json")
    for name, digest in previous["frozen_files"].items():
        require(file_sha256(root / name) == digest, f"Existing frozen asset changed: {name}")
    names = set(previous["frozen_files"])
    names.add("configs/anonymizer/controlnet_v1.yaml")
    for directory in ("checkpoints/anonymizer/controlnet_v1/best",
                      "checkpoints/external/sd-v1-5",
                      "outputs/reports/val/cgan_paired", "outputs/reports/val/joint",
                      "outputs/reports/val/quality"):
        candidates = ((root / directory).rglob("*") if directory.startswith("checkpoints/")
                      else (root / directory).glob("*"))
        names.update(str(p.relative_to(root)) for p in candidates
                     if p.is_file())
    names.update(("outputs/reports/val/cgan_preflight.json",
                  "outputs/reports/val/cgan_completion.json"))
    names.update(str(p.relative_to(root)) for p in (root / "configs/eval").glob(
        "*controlnet_val_*.yaml"))
    metadata = read(root, "checkpoints/anonymizer/controlnet_v1/best/metadata.json")
    require(metadata["epoch"] == 11 and metadata["global_step"] == 9540,
            "ControlNet best checkpoint changed")
    report = dict(status="frozen", started_at=now(), samples=len(selected),
                  split="val", missing_geometry=12,
                  paths_sha256=previous["paths_sha256"],
                  commit=subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                 cwd=root, text=True).strip(),
                  frozen_files={p: file_sha256(root / p) for p in sorted(names)},
                  baseline_strengths=[0, .25, .5, .75, 1],
                  strengths=[i / 20 for i in range(12, 20)],
                  generation_seed=42, generation_batch_size=8,
                  checkpoint_epoch_zero_based=11, checkpoint_epoch_display=12)
    write_json(target, report)
    print(f"CONTROLNET_VAL_PREFLIGHT_OK frozen_files={len(names)}", flush=True)


def complete(root, phase):
    target = root / REPORT_ROOT / phase / "completion.json"
    require(not target.exists(), f"Completion already exists: {target}")
    frozen = read(root, REPORT_ROOT / "preflight.json")
    for name, digest in frozen["frozen_files"].items():
        require(file_sha256(root / name) == digest, f"Frozen asset changed: {name}")
    scope_path = root / REPORT_ROOT / "scope_preflight.json"
    if scope_path.exists():
        for name, digest in json.loads(scope_path.read_text())["frozen_files"].items():
            require(file_sha256(root / name) == digest, f"Amended scope changed: {name}")
    paths = [r.path for r in records(root)]
    strengths = ([0, .25, .5, .75, 1] if phase == "baseline" else
                 [i / 20 for i in range(12, 20)] if phase == "dense_band" else
                 [i / 20 for i in range(21)])
    joint = read(root, REPORT_ROOT / phase / "joint.json")
    quality = read(root, REPORT_ROOT / phase / "quality.json")
    au = read(root, REPORT_ROOT / phase / "au.json")
    cgan = read(root, "outputs/reports/val/joint/v6_best.json")
    require(joint["far_calibration"]["evaluated_on_calibration_set"], "Missing Val disclosure")
    require(math.isclose(joint["far_calibration"]["threshold"],
                         cgan["far_calibration"]["threshold"], abs_tol=1e-8),
            "FAR threshold differs from cGAN")
    require(joint["identity_checkpoint_epoch"] == 69
            and joint["expression_checkpoint_epoch"] == 49, "Evaluator checkpoint changed")
    for report in (joint, quality, au):
        require(report["split"] == "val" and report["samples"] == len(paths),
                "Report sample/split mismatch")
    require(len(joint["runs"]) == len(strengths) + 1, "Wrong joint run count")
    require(len(quality["runs"]) == len(au["runs"]) == len(strengths), "Wrong metric run count")
    for section in ("privacy", "utility"):
        require(joint["runs"][0][section] == cgan["runs"][0][section],
                "Original metrics differ from cGAN")
    require(au["arrays_sha256"] == file_sha256(root / REPORT_ROOT / phase / "au.npz"),
            "AU array hash mismatch")
    require(au["reference_target_max_abs_error"] <= 1e-6, "AU target mismatch")
    with np.load(root / REPORT_ROOT / phase / "au.npz", allow_pickle=False) as loaded:
        arrays = dict(loaded)
    with np.load(root / REPORT_ROOT / phase / "joint.npz", allow_pickle=False) as loaded:
        predictions = dict(loaded)
    require(list(arrays["paths"]) == list(predictions["paths"]) == paths, "Array paths differ")
    quality_rows = {r["run"]: r for r in quality["runs"]}
    rows, evidence = [], []
    for strength, row in zip(strengths, joint["runs"][1:], strict=True):
        name = strength_run_name(strength)
        folder = root / IMAGE_ROOT / name
        manifest = read(folder, "manifest.json")
        require(row["run"] == name and row["strength"] == strength, "Joint run mismatch")
        require(manifest["split"] == "val" and manifest["count"] == len(paths)
                and manifest["skipped_missing_geometry"] == 12, "Generation sample mismatch")
        require(manifest["checkpoint_epoch"] == 11 and manifest["seed"] == 42
                and manifest["generation_batch_size"] == 8, "Generation protocol changed")
        require(manifest["num_inference_steps"] == 20
                and manifest["guidance_scale"] == 3.0
                and manifest["controlnet_conditioning_scale"] == 1.0, "Sampling changed")
        require([item["input"] for item in manifest["items"]] == paths, "Manifest order changed")
        require(all(item["status"] == "ok" and item["mask_source"] == "cached_inner_face_mask"
                    for item in manifest["items"]), "Mask provenance mismatch")
        expected = {Path(p).with_suffix(".png").as_posix() for p in paths}
        actual = {p.relative_to(folder).as_posix() for p in folder.rglob("*.png")}
        require(actual == expected, "PNG sample set mismatch")
        image_hashes = hashlib.sha256()
        for path in sorted(expected):
            with Image.open(folder / path) as image:
                require(image.format == "PNG" and image.size == (256, 256), "Invalid PNG")
                if strength == 0:
                    reference = root / "outputs/val/cache/controlnet_pins_canvas256" / path
                    with Image.open(reference) as original:
                        require(np.array_equal(np.asarray(image), np.asarray(original)),
                                "Original bypass pixels changed")
            image_hashes.update(path.encode())
            image_hashes.update(file_sha256(folder / path).encode())
        prediction = arrays[name + "_prediction"]
        error = arrays[name + "_error"]
        require(prediction.shape == error.shape == (len(paths), 12), "Wrong AU shape")
        require(np.isfinite(prediction).all() and np.isfinite(error).all(), "Nonfinite AU")
        require(np.array_equal(error, np.abs(prediction - arrays["target_au"])),
                "AU error mismatch")
        require(math.isclose(float(error.mean()), au["runs"][name]["raw_au_mae"], abs_tol=1e-9),
                "AU aggregation mismatch")
        q = quality_rows[name]
        require(q["samples"] == len(paths) and q["strength"] == strength, "Quality mismatch")
        cosine = predictions[name + "_cosine"]
        require(math.isclose(float(cosine.mean()), row["privacy"]["paired_cosine_mean"],
                             abs_tol=1e-8), "Cosine aggregation mismatch")
        if strength == 0:
            require(float(error.mean()) <= 1e-4 and row["utility"]["ecr"] == 1.0,
                    "Original bypass differs")
        rows.append(dict(strength=strength, top1=row["privacy"]["closed_set"]["top1"],
                         top5=row["privacy"]["closed_set"]["top5"],
                         paired_tar=row["privacy"]["paired_tar_at_val_far"],
                         paired_cosine=row["privacy"]["paired_cosine_mean"],
                         ecr=row["utility"]["ecr"], macro_ecr=row["utility"]["macro_ecr"],
                         raw_au_l1=float(error.mean()), clean_fid=q["clean_fid"],
                         face_detection_rate=q["face_detection_rate"]))
        evidence.append(dict(run=name, images=len(paths), png_set_sha256=image_hashes.hexdigest(),
                             manifest_sha256=file_sha256(folder / "manifest.json")))
    three_predictions = predictions
    if phase == "dense_band":
        with np.load(root / REPORT_ROOT / "baseline/joint.npz", allow_pickle=False) as loaded:
            three_predictions = dict(loaded)
        require(list(three_predictions["paths"]) == paths, "Baseline array paths differ")
    three = np.stack([three_predictions[strength_run_name(s) + "_cosine"] for s in (0, .5, 1)])
    report = dict(status="completed", finished_at=now(), split="val", samples=len(paths),
                  audit_commit=subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                       cwd=root, text=True).strip(),
                  strengths=strengths, total_images=len(paths)*len(strengths),
                  frozen_files_unchanged=len(frozen["frozen_files"]),
                  far_threshold=joint["far_calibration"]["threshold"],
                  evaluated_on_calibration_set=True, rows=rows, evidence=evidence,
                  three_point_monotonicity=monotonic_decrease_summary(np.asarray([0, .5, 1]),
                                                                    three),
                  three_point_monotonicity_source="baseline_strengths_0_0.5_1",
                  all_point_monotonicity=joint["strength_monotonicity"]["controlnet"],
                  cgan_v6_best=read(root, "outputs/reports/val/cgan_completion.json")
                  ["results"]["v6_best"],
                  limitations=["Val is the FAR calibration set; not independent Test",
                               "AU is teacher consistency, not expression ground truth",
                               "strength and cGAN alpha are different controls",
                               "Single training and generation seed"])
    if phase in ("dense", "dense_band"):
        baseline = read(root, REPORT_ROOT / "baseline/completion.json")
        for base in baseline["evidence"]:
            folder = root / IMAGE_ROOT / base["run"]
            require(file_sha256(folder / "manifest.json") == base["manifest_sha256"]
                    and png_fingerprint(folder) == base["png_set_sha256"],
                    "Baseline PNGs/manifests changed during dense scan")
        for base in baseline["rows"]:
            if base["strength"] not in strengths:
                continue
            current = next(r for r in rows if r["strength"] == base["strength"])
            require(all(math.isclose(current[key], value, rel_tol=0, abs_tol=1e-6)
                        for key, value in base.items()),
                    "Baseline metrics changed during dense scan")
        report["unique_generated_images_including_baseline"] = len(paths) * len(
            set(strengths).union(baseline["strengths"]))
    write_json(target, report)
    print(f"CONTROLNET_VAL_{phase.upper()}_VERIFIED", json.dumps(rows), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "resume", "baseline",
                                          "dense", "dense_band"))
    parser.add_argument("--project-root", default=".")
    args = parser.parse_args()
    root = Path(args.project_root).resolve()
    if args.phase == "preflight":
        preflight(root)
    elif args.phase == "resume":
        resume(root)
    else:
        complete(root, args.phase)


if __name__ == "__main__":
    main()
