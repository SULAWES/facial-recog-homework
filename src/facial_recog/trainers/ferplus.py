"""Fixed-budget distribution learning, independent of M3's hard-label selection loop."""

from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from facial_recog.core.utils import write_json


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    scaler: torch.amp.GradScaler,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict:
    training = optimizer is not None
    model.train(training)
    samples = steps = 0
    total = 0.0
    started = time.perf_counter()
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), torch.amp.autocast(
            device_type=device.type, dtype=torch.float16, enabled=scaler.is_enabled(),
        ):
            logits = model(images)
            if targets.shape != logits.shape or logits.shape != (len(images), 9):
                raise ValueError("M3+ v1 requires nine logits and nine probability targets")
            loss = F.cross_entropy(logits, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite FER+ soft-target CE")
        if training:
            scale = scaler.get_scale()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            steps += int(scaler.get_scale() >= scale)
        samples += len(images)
        total += float(loss.detach()) * len(images)
    if not samples or (training and not steps):
        raise FloatingPointError("Empty epoch or all AMP updates skipped")
    return {
        "soft_ce": total / samples, "samples": samples, "optimizer_steps": steps,
        "seconds": time.perf_counter() - started,
    }


def fit(
    model: nn.Module,
    train: DataLoader,
    val: DataLoader,
    config: dict,
    device: torch.device,
    directory: Path,
    metadata: dict,
    *,
    smoke: bool = False,
) -> list[dict]:
    directory.mkdir(parents=True, exist_ok=False)
    model.to(device)
    model.set_backbone_trainable(True)
    opt = config["optimizer"]
    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": opt["backbone_lr"]},
            {"params": model.classifier.parameters(), "lr": opt["head_lr"]},
        ],
        weight_decay=opt["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best = float("inf")
    history = []
    epochs = 1 if smoke else config["epochs"]
    for epoch in range(1, epochs + 1):
        lr = scheduler.get_last_lr()
        training = run_epoch(model, train, device, scaler, optimizer)
        validation = run_epoch(model, val, device, scaler)
        scheduler.step()
        improved = validation["soft_ce"] < best
        if improved:
            best = validation["soft_ce"]
        history.append({"epoch": epoch, "train": training, "val": validation, "lr": lr})
        state = {
            "epoch": epoch, "best_val_soft_ce": best,
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
            "metadata": metadata,
        }
        if improved:
            torch.save(state, directory / "best.pt")
        torch.save(state, directory / "last.pt")
        write_json(directory / "history.json", history)
        print(
            f"epoch={epoch}/{epochs} steps={training['optimizer_steps']}/{len(train)} "
            f"train_soft_ce={training['soft_ce']:.7f} val_soft_ce={validation['soft_ce']:.7f} "
            f"best={best:.7f} seconds={training['seconds'] + validation['seconds']:.1f}",
            flush=True,
        )
    return history
