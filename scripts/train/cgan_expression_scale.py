"""Reproduce the training run in a fresh compute tree with the frozen calibration.

Run from the project root. The check command never starts a trainer or writes data.
The train command requires new smoke, checkpoint and report directories.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import torch

from facial_recog.core.config import load_runtime_config
from facial_recog.core.utils import write_json
from facial_recog.datasets.manifest import read_manifest
from scripts.eval.compare_cgan_v4_v5 import (
    CONFIGS,
    EXPRESSION_VARIANTS,
    finite_tree,
    git_commit,
    sha256,
    verify_expression_trial,
)

EXPECTED = {
    "manifest_sha256": "417b0c991c8a320c4d5cc1975c191f9ceb1be0f068a5f532685263d56d88b81e",
    "calibration_sha256": "f4dd44413893b8047a31a6a7da22bf86626ae4cb02a55495739614ef5731b84d",
    "train_path_digest": "51388c7345a184dc489874d0a12b24cb811efc58b22287a3820dd9881691bc9f",
    "validation_path_digest": "89c3e1d829211560f70ea8a2d68691dcbccc162cdfb08f8c17ef817e40f055c6",
}


def run_paths(variant):
    if variant not in EXPRESSION_VARIANTS:
        raise ValueError("Unknown expression experiment")
    return (
        Path(CONFIGS[variant]),
        Path(f"outputs/reports/validation/cgan_{variant}_training"),
        Path(f"checkpoints/smoke/cgan_{variant}_batch96"),
    )


def check_inputs(config):
    data = config["data"]
    manifest = Path(data["manifest"])
    calibration = Path(config["aux_identity"]["calibration_path"])
    records = read_manifest(manifest, data["train_split"])
    valid = [r.path for r in records
             if (Path(data["geometry_root"]) / Path(r.path).with_suffix(".npz")).is_file()]
    if len(records) != 27000 or len(set(valid)) != len(valid) or len(valid) != 26941:
        raise ValueError("CelebA-HQ Train geometry set changed")
    if any(not (Path(data["input_root"]) / name).is_file() for name in valid):
        raise FileNotFoundError("Missing training images")
    generator = torch.Generator().manual_seed(config["seed"])
    order = torch.randperm(len(valid), generator=generator).tolist()
    split = data["validation_size"]

    def digest(indices):
        return hashlib.sha256("\n".join(valid[i] for i in indices).encode()).hexdigest()

    actual = dict(
        manifest_sha256=sha256(manifest), calibration_sha256=sha256(calibration),
        train_path_digest=digest(order[split:]), validation_path_digest=digest(order[:split]),
    )
    if actual != EXPECTED:
        raise ValueError("Training split, order or calibration differs from the frozen run")
    return dict(train=len(valid) - split, validation=split, **actual)


def launch(config, inputs, variant="expression_scale"):
    source, report, smoke = run_paths(variant)
    if load_runtime_config(source, "cgan") != config:
        raise ValueError("Training configuration differs from the selected variant")
    if variant != "expression_scale":
        reference = load_runtime_config(CONFIGS["expression_scale"], "cgan")
        verify_expression_trial(reference, config, variant)
    if config["training"]["batch_size"] != 96 or config["training"]["epochs"] != 40:
        raise ValueError("Unexpected training batch size or epoch count")
    if subprocess.check_output(["git", "status", "--porcelain"]):
        raise RuntimeError("Training requires a clean compute tree")
    for location in (report, smoke, Path(config["output"]["checkpoint_dir"]),
                     Path(config["output"]["inference_root"])):
        if location.exists():
            raise FileExistsError(location)
    command = [sys.executable, "-u", "-m", "facial_recog.cli.train_cgan",
               "--config", str(source), "--device", "cuda"]
    commit = git_commit(Path.cwd())
    config_hash = sha256(source)
    subprocess.run([
        *command, "--limit", "240", "--epochs", "1", "--workers", "4",
        "--calibration-path", config["aux_identity"]["calibration_path"],
        "--checkpoint-dir", str(smoke),
    ], check=True)
    for name in ("best", "last"):
        state = torch.load(smoke / f"{name}.pt", map_location="cpu", weights_only=False)
        finite_tree(state)
        if state["global_step"] != 2 or state["epoch"] != 1:
            raise ValueError("Expected two smoke batches of 96")
        del state
    if (
        git_commit(Path.cwd()) != commit or sha256(source) != config_hash
        or subprocess.check_output(["git", "status", "--porcelain"])
    ):
        raise ValueError("Training code or configuration changed after smoke")
    report.mkdir(parents=True, exist_ok=False)
    write_json(report / "training_start.json", dict(
        status="started", started_at=datetime.now().astimezone().isoformat(),
        training_commit=commit, config_sha256=config_hash, config=config, from_scratch=True,
        smoke=str(smoke), screen=os.getenv("STY"), **inputs,
    ))
    result = subprocess.run(command, check=False)
    write_json(report / "process_exit.json", dict(
        status="completed" if result.returncode == 0 else "failed",
        exit_code=result.returncode, finished_at=datetime.now().astimezone().isoformat(),
    ))
    result.check_returncode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "train"))
    parser.add_argument("--variant", choices=EXPRESSION_VARIANTS, default="expression_scale")
    args = parser.parse_args()
    config = load_runtime_config(run_paths(args.variant)[0], "cgan")
    inputs = check_inputs(config)
    print("DATA_OK", inputs, flush=True)
    if args.mode == "train":
        launch(config, inputs, args.variant)
