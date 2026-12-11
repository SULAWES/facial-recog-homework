"""Re-score frozen cGAN PNGs with two M3 evaluators; preserve historical reports."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
import yaml

from facial_recog.cli import eval_joint
from facial_recog.core.config import load_runtime_config
from facial_recog.core.utils import write_json

REPORT = Path("outputs/reports/validation/cgan_m3_evaluator_comparison")
LABELS = ("v6_best", "structure_rgb_best")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def base_path(split, label):
    name = (f"joint_cgan_{label}_structure_rgb_comparison" if split == "test"
            else f"joint_val_{label}")
    return Path("configs/eval") / f"{name}.yaml"


def new_path(split, label):
    return Path("configs/eval") / f"joint_cgan_{label}_{split}_m3_pretrained.yaml"


def preflight(root):
    destination = root / REPORT / "preflight.json"
    require(not destination.exists(), "Preflight already exists")
    files, images = set(), set()
    for split in ("test", "val"):
        for label in LABELS:
            old_path, path = base_path(split, label), new_path(split, label)
            old = load_runtime_config(root / old_path, "joint_eval")
            new = load_runtime_config(root / path, "joint_eval")
            for key in ("data", "anonymized", "privacy", "utility"):
                require(old[key] == new[key], f"Different {key} protocol")
            require(old["models"]["identity"] == new["models"]["identity"], "M1 changed")
            require(old["models"]["expression"]["tta_horizontal_flip"]
                    == new["models"]["expression"]["tta_horizontal_flip"], "TTA changed")
            require(not (root / new["output"]["report"]).exists(), "Output already exists")
            files.update((str(old_path), str(path), old["data"]["manifest"]))
            files.update(old["output"].values())
            for config in (old, new):
                for model in config["models"].values():
                    files.update((model["config"], model["checkpoint"]))
            for run in old["anonymized"]["runs"]:
                folder = root / old["anonymized"]["root"] / run
                files.add(str((folder / "manifest.json").relative_to(root)))
                paths = list(folder.rglob("*.png"))
                require(len(paths) == (2585 if split == "test" else 2604), "PNG count changed")
                images.update(str(path.relative_to(root)) for path in paths)
    frozen = {name: digest(root / name) for name in sorted(files | images)}
    result = dict(status="frozen", images=len(images), files=frozen,
                  code_commit=subprocess.check_output(
                      ["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
                  scope="v6 and structure_rgb best, Test/Val, alpha 0/0.5/1",
                  change="M3 package: architecture, pretraining, native input 48 to 112",
                  limitations="Pins has no expression ground truth; this measures sensitivity")
    write_json(destination, result)
    print(f"PREFLIGHT_OK images={len(images)} frozen_files={len(frozen)}", flush=True)


def evaluate(root, split, label, evaluator, *, smoke=False):
    base = new_path(split, label) if evaluator == "pretrained" else base_path(split, label)
    config = load_runtime_config(root / base, "joint_eval")
    folder = REPORT / ("smoke" if smoke else split)
    stem = folder / f"{label}_{evaluator}"
    config["output"] = {key: str(stem.with_suffix(extension)) for key, extension in
                        (("report", ".json"), ("table", ".csv"), ("plot", ".png"))}
    path = root / stem.with_suffix(".yaml")
    require(not path.exists(), f"Evaluation already started: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    torch.cuda.reset_peak_memory_stats()
    result = eval_joint.evaluate(Namespace(
        project_root=str(root), config=str(path), device="cuda", limit=256 if smoke else None,
        predictions=str(root / stem.with_suffix(".npz"))))
    require(result["expression_checkpoint_epoch"] == (39 if evaluator == "pretrained" else 49),
            "Wrong M3 epoch")
    require(result["identity_checkpoint_epoch"] == 69, "Wrong M1 epoch")
    peak = dict(allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,
                reserved_gib=torch.cuda.max_memory_reserved() / 1024**3)
    torch.cuda.empty_cache()
    print(f"EVALUATION_OK {split} {label} {evaluator} samples={result['samples']}", flush=True)
    return result, peak


def agreement_interval(delta, labels):
    """Identity-cluster bootstrap, image-weighted mean; sampling uncertainty only."""
    identities = np.unique(labels)
    counts = np.asarray([(labels == value).sum() for value in identities])
    sums = np.asarray([delta[labels == value].sum() for value in identities])
    draw = np.random.default_rng(42).integers(0, len(identities), (5000, len(identities)))
    values = sums[draw].sum(1) / counts[draw].sum(1)
    return np.quantile(values, [0.025, 0.975]).tolist()


def run(root):
    directory = root / REPORT
    require((directory / "smoke/acceptance.json").is_file(), "GPU smoke must pass first")
    require(not (directory / "completion.json").exists(), "Completion already exists")
    frozen = json.loads((directory / "preflight.json").read_text())
    summary = {}
    for split in ("test", "val"):
        summary[split] = {}
        for label in LABELS:
            reports = {}
            for evaluator in ("scratch", "pretrained"):
                reports[evaluator], _ = evaluate(root, split, label, evaluator)
            old_config = load_runtime_config(root / base_path(split, label), "joint_eval")
            historical = json.loads((root / old_config["output"]["report"]).read_text())
            left, right = reports["scratch"], reports["pretrained"]
            require(left["samples"] == right["samples"] == historical["samples"], "Count changed")
            require(left["runs"] == historical["runs"], "Scratch replay differs from history")
            for a, b in zip(left["runs"], right["runs"], strict=True):
                require(a["privacy"] == b["privacy"], "M1 privacy changed during M3 swap")
            a = np.load(directory / split / f"{label}_scratch.npz")
            b = np.load(directory / split / f"{label}_pretrained.npz")
            require(np.array_equal(a["paths"], b["paths"]), "Sample order mismatch")
            require(np.array_equal(a["labels"], b["labels"]), "Identity labels differ")
            original_a = a["original_probabilities"].argmax(1)
            original_b = b["original_probabilities"].argmax(1)
            confident = ((a["original_probabilities"].max(1) >= 0.7)
                         & (b["original_probabilities"].max(1) >= 0.7))
            rows = []
            for la, lb in zip(left["runs"][1:], right["runs"][1:], strict=True):
                key = la["run"] + "_probabilities"
                score_a = (a[key].argmax(1) == original_a).astype(float)
                score_b = (b[key].argmax(1) == original_b).astype(float)
                require(np.isfinite(a[key]).all() and np.isfinite(b[key]).all(), "Nonfinite M3")
                rows.append(dict(alpha=la["strength"], scratch=la["utility"],
                                 pretrained=lb["utility"],
                                 delta_ecr=float(np.mean(score_b - score_a)),
                                 delta_ecr_ci95=agreement_interval(score_b - score_a, a["labels"]),
                                 common_confident_count=int(confident.sum()),
                                 common_confident_ecr={
                                     name: (float(score[confident].mean())
                                            if confident.any() else None)
                                     for name, score in (("scratch", score_a),
                                                         ("pretrained", score_b))}))
            summary[split][label] = dict(
                samples=left["samples"], scratch_original=left["runs"][0]["utility"],
                pretrained_original=right["runs"][0]["utility"],
                original_label_agreement=float(np.mean(original_a == original_b)), by_alpha=rows)
    for name, value in frozen["files"].items():
        require(digest(root / name) == value, f"Frozen file changed: {name}")
    write_json(directory / "completion.json", dict(
        status="completed", frozen_files_unchanged=len(frozen["files"]),
        images_unchanged=frozen["images"], scratch_replay_exact=True, privacy_unchanged=True,
        results=summary, limitations=[
            "ECR is agreement within each evaluator, not labeled expression accuracy",
            "Macro-ECR uses different original predicted class assignments",
            "FER accuracy does not establish Pins-domain superiority",
            "Bootstrap covers paired identity sampling, not training-seed uncertainty",
            "Native input size changes with M3; not a pretraining-only ablation"]))
    print("M3_COMPARISON_COMPLETE", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "smoke", "run"))
    parser.add_argument("--project-root", default=".")
    args = parser.parse_args()
    root = Path(args.project_root).resolve()
    if args.phase == "preflight":
        preflight(root)
    elif args.phase == "smoke":
        require((root / REPORT / "preflight.json").is_file(), "Freeze assets first")
        report, peak = evaluate(root, "test", "v6_best", "pretrained", smoke=True)
        require(report["samples"] == 256 and report["inference_batch_size"] == 256,
                "Wrong smoke batch size")
        write_json(root / REPORT / "smoke/acceptance.json", dict(status="passed", **peak))
        print("GPU_SMOKE_OK", peak, flush=True)
    else:
        run(root)


if __name__ == "__main__":
    main()
