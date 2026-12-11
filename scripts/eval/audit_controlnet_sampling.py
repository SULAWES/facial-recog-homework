"""Freeze and audit six single-point ControlNet sampling ablations on Pins Val."""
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

VARIANTS = ("negative", "prompt_negative", "cfg2", "cfg4p5", "end0p75", "align_color")
REPORT = Path("outputs/reports/val/controlnet_sampling")
IMAGES = Path("outputs/val/anonymized/controlnet_sampling")
PREVIOUS = Path("outputs/reports/val/controlnet_v1")
RUN = "controlnet_strength0p8"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(root, path):
    return json.loads((root / path).read_text())


def now():
    return datetime.now(ZoneInfo("Asia/Singapore")).isoformat()


def commit(root):
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def image_fingerprint(folder, paths):
    expected = {Path(p).with_suffix(".png").as_posix() for p in paths}
    require({p.relative_to(folder).as_posix() for p in folder.rglob("*.png")} == expected,
            f"PNG set mismatch: {folder}")
    digest = hashlib.sha256()
    for path in sorted(expected):
        with Image.open(folder / path) as image:
            require(image.format == "PNG" and image.size == (256, 256), "Invalid image")
        digest.update(path.encode())
        digest.update(file_sha256(folder / path).encode())
    return digest.hexdigest()


def sample_paths(root):
    records = read_manifest(root / "data/processed/pins/splits.csv", "val")
    paths = [r.path for r in records if (root / "data/processed/pins/geometry" /
                                       Path(r.path).with_suffix(".npz")).is_file()]
    require(len(records) == 2616 and len(paths) == len(set(paths)) == 2604,
            "Pins Val common subset changed")
    require(hashlib.sha256("\n".join(paths).encode()).hexdigest()
            == read(root, PREVIOUS / "preflight.json")["paths_sha256"], "Path order changed")
    return paths


def verify_old_images(root, evidence, paths):
    for name, item in evidence.items():
        folder = root / "outputs/val/anonymized/controlnet_v1" / name
        require(file_sha256(folder / "manifest.json") == item["manifest_sha256"],
                f"Old manifest changed: {name}")
        require(image_fingerprint(folder, paths) == item["png_set_sha256"],
                f"Old PNGs changed: {name}")


def preflight(root):
    require(not (root / REPORT / "preflight.json").exists() and not (root / IMAGES).exists(),
            "Experiment outputs already exist")
    paths = sample_paths(root)
    frozen = read(root, PREVIOUS / "preflight.json")["frozen_files"]
    frozen.update(read(root, PREVIOUS / "scope_preflight.json")["frozen_files"])
    for name, digest in frozen.items():
        require(file_sha256(root / name) == digest, f"Frozen asset changed: {name}")
    evidence = {}
    for phase in ("baseline", "dense_band"):
        previous = read(root, PREVIOUS / phase / "completion.json")
        require(previous["status"] == "completed", "Previous evaluation incomplete")
        evidence.update({r["run"]: r for r in previous["evidence"]})
    verify_old_images(root, evidence, paths)
    baseline = load_runtime_config(root / "configs/eval/joint_controlnet_val_baseline.yaml",
                                   "joint_eval")
    for name in VARIANTS:
        current = load_runtime_config(root / f"configs/eval/joint_controlnet_sampling_{name}.yaml",
                                      "joint_eval")
        for section in ("data", "models", "privacy", "utility"):
            require(current[section] == baseline[section], f"Protocol changed: {section}")
        require(current["anonymized"]["runs"] == [RUN], "Expected single-point evaluation")
    names = set(frozen)
    names.update(str(p.relative_to(root)) for folder in (PREVIOUS, PREVIOUS / "baseline",
                                                        PREVIOUS / "dense_band")
                 for p in (root / folder).glob("*") if p.is_file())
    names.update(str(p.relative_to(root)) for p in (root / "configs").rglob(
        "*controlnet_sampling*.yaml"))
    smoke = "outputs/smoke/controlnet_sampling/verification.json"
    require(read(root, smoke)["status"] == "passed", "Sampling smoke is incomplete")
    names.add(smoke)
    report = dict(status="frozen", started_at=now(), commit=commit(root), samples=len(paths),
                  split="val", strength=.8, variants=list(VARIANTS), training=False,
                  checkpoint_epoch_display=12, generation_seed=42, generation_batch_size=8,
                  frozen_files={p: file_sha256(root / p) for p in sorted(names)},
                  previous_image_evidence=evidence,
                  paths_sha256=hashlib.sha256("\n".join(paths).encode()).hexdigest())
    write_json(root / REPORT / "preflight.json", report)
    print("CONTROLNET_SAMPLING_PREFLIGHT_OK", len(names), flush=True)


def complete(root):
    require(not (root / REPORT / "completion.json").exists(), "Completion already exists")
    frozen = read(root, REPORT / "preflight.json")
    for name, digest in frozen["frozen_files"].items():
        require(file_sha256(root / name) == digest, f"Frozen asset changed: {name}")
    paths = sample_paths(root)
    verify_old_images(root, frozen["previous_image_evidence"], paths)
    old = read(root, PREVIOUS / "dense_band/completion.json")
    baseline = next(r for r in old["rows"] if r["strength"] == .8)
    old_joint = read(root, PREVIOUS / "dense_band/joint.json")
    quality = read(root, REPORT / "quality.json")
    require(quality["split"] == "val" and quality["samples"] == len(paths), "Quality scope")
    qrows = {r["run"]: r for r in quality["runs"]}
    require(set(qrows) == {"baseline", *VARIANTS}, "Quality variants mismatch")
    for key in ("clean_fid", "face_detection_rate"):
        require(math.isclose(qrows["baseline"][key], baseline[key], rel_tol=0, abs_tol=1e-6),
                "Baseline quality changed")
    rows, evidence = [dict(variant="baseline", **baseline)], []
    for name in VARIANTS:
        config_path = root / f"configs/anonymizer/controlnet_sampling_{name}.yaml"
        config = load_runtime_config(config_path, "controlnet")
        folder = root / IMAGES / name / RUN
        manifest = read(folder, "manifest.json")
        require(manifest["split"] == "val" and manifest["count"] == len(paths)
                and manifest["skipped_missing_geometry"] == 12, "Manifest subset mismatch")
        require([i["input"] for i in manifest["items"]] == paths
                and all(i["status"] == "ok" and i["mask_source"] == "cached_inner_face_mask"
                        for i in manifest["items"]), "Sample order/mask mismatch")
        for key, value in dict(strength=.8, seed=42, generation_batch_size=8,
                               checkpoint_epoch=11, num_inference_steps=20,
                               effective_num_inference_steps=16, precision="bf16",
                               control_guidance_start=0.0).items():
            require(manifest[key] == value, f"Generation protocol changed: {key}")
        require(manifest["config_sha256"] == file_sha256(config_path), "Config hash mismatch")
        for key in ("prompt", "negative_prompt"):
            require(manifest[key] == config["model"][key], f"Prompt mismatch: {name}")
        for key in ("guidance_scale", "controlnet_conditioning_scale", "control_guidance_end",
                    "scheduler", "eta"):
            require(manifest[key] == config["sampling"][key], f"Sampling mismatch: {key}")
        require(manifest["composition"] == config["composition"], "Composition mismatch")
        fingerprint = image_fingerprint(folder, paths)
        j = read(root, REPORT / name / "joint.json")
        a = read(root, REPORT / name / "au.json")
        for report in (j, a):
            require(report["split"] == "val" and report["samples"] == len(paths), "Report scope")
        require(j["far_calibration"] == old_joint["far_calibration"], "FAR calibration changed")
        require(j["identity_checkpoint_epoch"] == 69 and j["expression_checkpoint_epoch"] == 49,
                "Evaluator changed")
        for key in ("privacy", "utility"):
            require(j["runs"][0][key] == old_joint["runs"][0][key], "Original metrics changed")
        require(len(j["runs"]) == 2 and not j["strength_monotonicity"],
                "Single-point ablations must not be used for strength monotonicity")
        require(a["reference_target_max_abs_error"] <= 1e-6, "AU reference changed")
        require(a["arrays_sha256"] == file_sha256(root / REPORT / name / "au.npz"), "AU hash")
        with np.load(root / REPORT / name / "au.npz", allow_pickle=False) as arrays:
            require(list(arrays["paths"]) == paths, "AU paths mismatch")
            error = arrays[RUN + "_error"]
            require(error.shape == (len(paths), 12) and np.isfinite(error).all(), "Invalid AU")
            require(np.array_equal(error, np.abs(arrays[RUN + "_prediction"]-arrays["target_au"])),
                    "AU error mismatch")
            require(math.isclose(float(error.mean()), a["runs"][RUN]["raw_au_mae"], abs_tol=1e-9),
                    "AU reduction mismatch")
        privacy, utility = j["runs"][1]["privacy"], j["runs"][1]["utility"]
        with np.load(root / REPORT / name / "joint.npz", allow_pickle=False) as arrays:
            require(list(arrays["paths"]) == paths, "Joint paths mismatch")
            require(math.isclose(float(arrays[RUN+"_cosine"].mean()),
                                 privacy["paired_cosine_mean"], abs_tol=1e-8), "Cosine mismatch")
        q = qrows[name]
        require(q["samples"] == len(paths) and q["strength"] == .8, "Quality sample count")
        row = dict(variant=name, strength=.8, top1=privacy["closed_set"]["top1"],
                   top5=privacy["closed_set"]["top5"], paired_tar=privacy["paired_tar_at_val_far"],
                   paired_cosine=privacy["paired_cosine_mean"], ecr=utility["ecr"],
                   macro_ecr=utility["macro_ecr"], raw_au_l1=a["runs"][RUN]["raw_au_mae"],
                   clean_fid=q["clean_fid"], face_detection_rate=q["face_detection_rate"])
        row["delta_from_baseline"] = {k: row[k]-baseline[k] for k in baseline if k != "strength"}
        row["nearest_original_strength_by_tar"] = min(
            old["rows"], key=lambda r: abs(r["paired_tar"]-row["paired_tar"]))["strength"]
        rows.append(row)
        evidence.append(dict(variant=name, config=str(config_path.relative_to(root)),
                             config_sha256=file_sha256(config_path), png_set_sha256=fingerprint,
                             manifest_sha256=file_sha256(folder / "manifest.json")))
    report = dict(status="completed", finished_at=now(), commit=commit(root), samples=len(paths),
                  split="val", strength=.8, new_images=len(paths)*len(VARIANTS),
                  frozen_files_unchanged=len(frozen["frozen_files"]),
                  previous_images_unchanged=len(paths)*len(frozen["previous_image_evidence"]),
                  far_threshold=old["far_threshold"], evaluated_on_calibration_set=True,
                  rows=rows, evidence=evidence, cgan_v6_best=old["cgan_v6_best"],
                  limitations=["Single strength and seed; no monotonicity claim",
                               "Val is the FAR calibration set; not independent Test",
                               "AU is teacher consistency, not expression ground truth",
                               "Prompt/CFG comparisons are sequential, not a full factorial",
                               "Quality or utility gains can accompany increased identity leakage"])
    write_json(root / REPORT / "completion.json", report)
    print("CONTROLNET_SAMPLING_COMPLETE", json.dumps(rows), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "complete"))
    parser.add_argument("--project-root", default=".")
    args = parser.parse_args()
    (preflight if args.phase == "preflight" else complete)(Path(args.project_root).resolve())


if __name__ == "__main__":
    main()
