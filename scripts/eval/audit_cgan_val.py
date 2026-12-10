"""Freeze and verify the four-checkpoint cGAN Val completion without retraining."""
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

from facial_recog.core.config import load_runtime_config
from facial_recog.core.utils import write_json
from facial_recog.datasets.manifest import read_manifest

LABELS = ("v6_best", "v6_last", "structure_rgb_best", "structure_rgb_last")
CONFIGS = {
    "v6": "configs/anonymizer/cgan_alpha_v6_contour_decay.yaml",
    "structure_rgb": "configs/anonymizer/cgan_structure_rgb_bottleneck.yaml",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def now():
    return datetime.now(ZoneInfo("Asia/Singapore")).isoformat()


def configs(root):
    return {label: load_runtime_config(root / f"configs/eval/joint_val_{label}.yaml", "joint_eval")
            for label in LABELS}


def val_records(root):
    manifest = root / "data/processed/pins/splits.csv"
    records = read_manifest(manifest, "val")
    geometry_root = root / "data/processed/pins/geometry"
    valid = [r for r in records if (geometry_root / Path(r.path).with_suffix(".npz")).is_file()]
    require(len(records) == 2616 and len(valid) == 2604, "Pins Val geometry subset changed")
    paths = {r.path for r in valid}
    require(len(paths) == len(valid), "Duplicate Val paths")
    for split in ("train", "test"):
        require(not paths.intersection(r.path for r in read_manifest(manifest, split)),
                f"Val overlaps {split}")
    return valid


def preflight(root):
    destination = root / "outputs/reports/val/cgan_preflight.json"
    require(not destination.exists(), "Val preflight already exists; use its frozen evidence")
    records = val_records(root)
    evaluation = configs(root)
    frozen = {"data/processed/pins/splits.csv"}
    outputs = set()
    for label, config in evaluation.items():
        require(config["data"]["split"] == "val", "Expected Val config")
        require(config["data"] == evaluation[LABELS[0]]["data"], "Different data protocols")
        require(config["models"] == evaluation[LABELS[0]]["models"], "Different evaluators")
        frozen.add(f"configs/eval/joint_val_{label}.yaml")
        outputs.add(config["anonymized"]["root"])
        for component in config["models"].values():
            frozen.update((component["config"], component["checkpoint"]))
        version, checkpoint = label.rsplit("_", 1)
        training = load_runtime_config(root / CONFIGS[version], "cgan")
        frozen.update((CONFIGS[version], training["output"]["checkpoint_dir"] + f"/{checkpoint}.pt",
                       training["output"]["checkpoint_dir"] + "/history.json",
                       training["aux_identity"]["calibration_path"],
                       training["aux_au"]["checkpoint"]))
    quality = load_runtime_config(root / "configs/eval/quality_cgan_val.yaml", "quality_eval")
    require(quality["data"]["split"] == "val", "Quality split mismatch")
    frozen.update(("configs/eval/quality_cgan_val.yaml", quality["detection"]["model_asset"]))
    for output in outputs:
        require(not (root / output).exists(), f"Val output already exists: {output}")
    for family in ("joint", "quality"):
        report_root = root / "outputs/reports" / family
        frozen.update(str(p.relative_to(root)) for p in report_root.glob("*.*") if p.is_file())
    for family in ("cgan_v5_v6_paired", "cgan_structure_rgb_bottleneck_paired"):
        frozen.update(str(p.relative_to(root))
                      for p in (root / "outputs/reports/validation" / family).glob("*.*")
                      if p.is_file())
    report = dict(status="frozen", started_at=now(), split="val", samples=2604,
                  missing_geometry=12, identities=len({r.label for r in records}),
                  verification_commit=subprocess.check_output(
                      ["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
                  paths_sha256=hashlib.sha256(
                      "\n".join(r.path for r in records).encode()).hexdigest(),
                  frozen_files={name: sha256(root / name) for name in sorted(frozen)},
                  scope="v6 and structure_rgb best/last, three alphas; frozen weights, no training")
    write_json(destination, report)
    print(f"VAL_PREFLIGHT_OK samples={len(records)} identities={report['identities']}", flush=True)
    return report


def complete(root):
    destination = root / "outputs/reports/val/cgan_completion.json"
    require(not destination.exists(), "Completion already exists")
    frozen = json.loads((root / "outputs/reports/val/cgan_preflight.json").read_text())
    for name, digest in frozen["frozen_files"].items():
        require(sha256(root / name) == digest, f"Frozen file changed: {name}")
    records = val_records(root)
    expected_paths = [r.path for r in records]
    directory = root / "outputs/reports/val/cgan_paired"
    pairing_path = directory / "proxy_pairing.json"
    pairing = json.loads(pairing_path.read_text())
    require(pairing["split"] == "val" and pairing["samples"] == 2604, "Pairing scope mismatch")
    paths = [item["input"] for item in pairing["items"]]
    require(paths == expected_paths, "Pairing sample order changed")
    arrays = np.load(directory / "paired_predictions.npz")
    require(list(arrays["paths"]) == paths, "AU path order mismatch")
    require(np.array_equal(arrays["proxy_indices"], [v["proxy_index"] for v in pairing["items"]]),
            "Proxy assignments differ")
    au = json.loads((directory / "pins_au_comparison.json").read_text())
    require(au["split"] == "val" and au["samples"] == 2604, "AU split/count mismatch")
    require(au["arrays_sha256"] == sha256(directory / "paired_predictions.npz"), "AU file changed")
    audit = json.loads((directory / "training_completion.json").read_text())
    quality_config = load_runtime_config(
        root / "configs/eval/quality_cgan_val.yaml", "quality_eval")
    quality = json.loads((root / quality_config["output"]["report"]).read_text())
    require(quality["split"] == "val" and quality["samples"] == 2604, "Quality scope mismatch")
    quality_rows = {r["run"]: r for r in quality["runs"]}
    require(len(quality_rows) == len(quality["runs"]) == 12, "Quality run count mismatch")
    results, evidence, internal = {}, [], {}
    baseline_original = None
    threshold = None
    for label, config in configs(root).items():
        joint = json.loads((root / config["output"]["report"]).read_text())
        require(joint["split"] == "val" and joint["samples"] == 2604
                and joint["missing_geometry"] == 12, "Joint scope mismatch")
        require(joint["identity_checkpoint_epoch"] == 69
                and joint["expression_checkpoint_epoch"] == 49, "Frozen evaluator changed")
        require(joint["far_calibration"]["evaluated_on_calibration_set"] is True,
                "Val threshold calibration must be disclosed")
        if baseline_original is None:
            baseline_original = joint["runs"][0]
            threshold = joint["far_calibration"]["threshold"]
        require(joint["runs"][0] == baseline_original, "Original metrics differ")
        require(joint["far_calibration"]["threshold"] == threshold, "Different FAR thresholds")
        version, checkpoint = label.rsplit("_", 1)
        expected_state = audit["versions"][version]["checkpoints"][checkpoint]
        training = load_runtime_config(root / CONFIGS[version], "cgan")
        history_path = root / training["output"]["checkpoint_dir"] / "history.json"
        history = json.loads(history_path.read_text())
        internal[label] = next(r for r in history if r["epoch"] == expected_state["epoch"])
        values = []
        require(len(joint["runs"]) == 4, "Expected original plus three alphas")
        for run, row in zip(config["anonymized"]["runs"], joint["runs"][1:], strict=True):
            folder = root / config["anonymized"]["root"] / run
            manifest = json.loads((folder / "manifest.json").read_text())
            require(manifest["split"] == "val" and manifest["count"] == 2604
                    and manifest["skipped_missing_geometry"] == 12, "Manifest scope mismatch")
            require(manifest["proxy_pairing_sha256"] == sha256(pairing_path),
                    "Pairing hash mismatch")
            require(manifest["checkpoint_sha256"] == expected_state["sha256"]
                    and manifest["checkpoint_epoch"] == expected_state["epoch"],
                    "Checkpoint mismatch")
            require([v["input"] for v in manifest["items"]] == paths, "Manifest order mismatch")
            require(all(v["status"] == "ok" and v["mask_source"] == "cached_inner_face_mask"
                        for v in manifest["items"]), "Mask provenance mismatch")
            files = {p.relative_to(folder).as_posix() for p in folder.rglob("*.png")}
            require(files == {str(Path(p).with_suffix(".png")) for p in paths}, "PNG set mismatch")
            for relative in files:
                with Image.open(folder / relative) as image:
                    require(image.size == (256, 256), "Wrong PNG canvas")
            key = label + "_" + run
            prediction = arrays[key + "_prediction"]
            error = arrays[key + "_error"]
            require(np.isfinite(prediction).all() and np.isfinite(error).all(), "Nonfinite AU")
            require(np.allclose(error, np.abs(prediction - arrays["target_au"])),
                    "AU error mismatch")
            require(math.isclose(float(error.mean()), au["runs"][key]["raw_au_mae"], abs_tol=1e-9),
                    "AU aggregation mismatch")
            q = quality_rows[key]
            require(q["samples"] == 2604 and q["strength"] == row["strength"],
                    "Quality row mismatch")
            require(math.isfinite(q["clean_fid"]) and 0 <= q["face_detection_rate"] <= 1,
                    "Invalid quality metric")
            values.append(dict(alpha=row["strength"], top1=row["privacy"]["closed_set"]["top1"],
                               top5=row["privacy"]["closed_set"]["top5"],
                               paired_tar=row["privacy"]["paired_tar_at_val_far"],
                               paired_cosine=row["privacy"]["paired_cosine_mean"],
                               ecr=row["utility"]["ecr"], macro_ecr=row["utility"]["macro_ecr"],
                               raw_au_l1=float(error.mean()), clean_fid=q["clean_fid"],
                               face_detection_rate=q["face_detection_rate"]))
            evidence.append(dict(label=label, alpha=row["strength"], images=len(files),
                                 manifest_sha256=sha256(folder / "manifest.json")))
        results[label] = dict(epoch=expected_state["epoch"], by_alpha=values,
                              monotonicity=joint["alpha_monotonicity"])
    require(sum(r["images"] for r in evidence) == 31248, "Incorrect total PNG count")
    report = dict(status="completed", finished_at=now(), split="val", samples=2604,
                  missing_geometry=12, identities=105, total_images=31248,
                  far_threshold=threshold, evaluated_on_calibration_set=True,
                  frozen_files_unchanged=len(frozen["frozen_files"]), results=results,
                  evidence=evidence, internal_validation=internal,
                  limitations=["Val was used for checkpoint selection and FAR calibration",
                               "AU uses the same frozen training teacher",
                               "Three alpha points do not establish dense monotonicity"])
    write_json(destination, report)
    print("CGAN_VAL_COMPLETION_VERIFIED", json.dumps(results), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "complete"))
    parser.add_argument("--project-root", default=".")
    args = parser.parse_args()
    (preflight if args.phase == "preflight" else complete)(Path(args.project_root).resolve())


if __name__ == "__main__":
    main()
