"""Run from the project root, after scripts.preprocess.audit_ferplus has passed."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from facial_recog.core.config import load_runtime_config
from facial_recog.core.utils import seed_everything, write_json
from facial_recog.datasets.ferplus import (
    AUDIT,
    CHECKPOINTS,
    CLASSES,
    CONFIG,
    REPORTS,
    SAMPLES,
    sha256,
)
from facial_recog.datasets.ferplus_torch import FERPlusDataset
from facial_recog.models.fer import build_fer_model
from facial_recog.trainers.ferplus import fit

SMOKE = CHECKPOINTS.with_name("m3_plus_v1_smoke")
IMAGENET_SHA256 = "b627a593bcbe140c234610266fe4f8ae95ea42fc881d091c9b6052e6b1d0590f"


def verify(directory: Path, config: dict, *, smoke: bool = False) -> dict:
    history = json.loads((directory / "history.json").read_text())
    epochs = 1 if smoke else config["epochs"]
    audit = json.loads((AUDIT / "audit.json").read_text())
    sizes = {s: audit["actual"][s]["samples"] for s in ("train", "val")}
    if smoke:
        sizes = {"train": config["batch_size"] * 4, "val": config["batch_size"]}
    if [r["epoch"] for r in history] != list(range(1, epochs + 1)):
        raise ValueError("Missing or incomplete epochs")
    for record in history:
        for split, size in sizes.items():
            metrics = record[split]
            if metrics["samples"] != size or not math.isfinite(metrics["soft_ce"]):
                raise ValueError(f"Invalid {split} metrics")
        if record["train"]["optimizer_steps"] <= 0 or record["val"]["optimizer_steps"] != 0:
            raise ValueError("Invalid optimizer step count")
    best = min(history, key=lambda r: r["val"]["soft_ce"])
    result = {
        "epochs": epochs, "best_epoch": best["epoch"], "best_val_soft_ce": best["val"]["soft_ce"],
        "sizes": sizes, "history_sha256": sha256(directory / "history.json"),
    }
    model = build_fer_model(config["model"])
    for tag, expected_epoch in (("best", best["epoch"]), ("last", epochs)):
        path = directory / f"{tag}.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        meta = state["metadata"]
        if (
            state["epoch"] != expected_epoch
            or state["best_val_soft_ce"] != result["best_val_soft_ce"]
            or state["scheduler"]["last_epoch"] != expected_epoch
            or state["scheduler"]["T_max"] != config["epochs"]
            or not state["optimizer"]["state"] or not state["scaler"]
            or meta["config"] != config or tuple(meta["classes"]) != CLASSES
            or meta["smoke"] != smoke or meta["samples_sha256"] != sha256(SAMPLES)
            or meta["audit_sha256"] != sha256(AUDIT / "audit.json")
            or meta["imagenet_sha256"] != IMAGENET_SHA256
            or meta["commit"] != result.setdefault("commit", meta["commit"])
        ):
            raise ValueError(f"Stale or inconsistent {tag} checkpoint")
        model.load_state_dict(state["model"], strict=True)
        if not all(torch.isfinite(t).all() for t in model.state_dict().values()):
            raise ValueError(f"Non-finite parameters in {tag}")
        result[f"{tag}_sha256"] = sha256(path)
        del state
    return result


def train(config: dict, *, smoke: bool, workers: int) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("M3+ v1 requires the CUDA training environment")
    directory = SMOKE if smoke else CHECKPOINTS
    report = REPORTS / ("smoke.json" if smoke else "training.json")
    if directory.exists() or report.exists():
        raise FileExistsError(f"Refusing to reuse {directory} or {report}")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if not smoke and subprocess.check_output(["git", "status", "--porcelain"]):
        raise ValueError("Record the exact training commit before the full run")
    cv2.setNumThreads(1)
    seed_everything(config["seed"])
    device = torch.device("cuda")
    batch = config["batch_size"]
    loaders = {}
    for split in ("train", "val"):
        dataset = FERPlusDataset(config, split)
        if smoke:
            size = batch * (4 if split == "train" else 1)
            dataset = Subset(dataset, np.linspace(0, len(dataset) - 1, size, dtype=int))
        loaders[split] = DataLoader(
            dataset, batch_size=batch, shuffle=split == "train", drop_last=False,
            num_workers=workers, pin_memory=True,
        )
    weights = Path(torch.hub.get_dir()) / "checkpoints/resnet34-b627a593.pth"
    model = build_fer_model(config["model"], initialize_pretrained=True)
    if sha256(weights) != IMAGENET_SHA256:
        raise ValueError("Unexpected ResNet-34 ImageNet weights")
    metadata = {
        "experiment": config["experiment"], "config": config, "classes": CLASSES,
        "commit": commit, "smoke": smoke, "workers": workers,
        "samples_sha256": sha256(SAMPLES), "audit_sha256": sha256(AUDIT / "audit.json"),
        "imagenet_sha256": IMAGENET_SHA256,
    }
    print(metadata, flush=True)
    fit(model, loaders["train"], loaders["val"], config, device, directory, metadata, smoke=smoke)
    result = verify(directory, config, smoke=smoke)
    result["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
    result["device"] = torch.cuda.get_device_name()
    write_json(report, result)
    print(result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "train", "verify"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    config = load_runtime_config(CONFIG, "ferplus")
    if args.action == "verify":
        print(verify(CHECKPOINTS, config))
    else:
        train(config, smoke=args.action == "smoke", workers=args.workers)


if __name__ == "__main__":
    main()
