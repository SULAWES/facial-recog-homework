from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from facial_recog.core.utils import write_json


class ClassificationTrainer:
    """AMP classification loop with validation selection and portable metadata."""

    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        *,
        device: torch.device,
        checkpoint_dir: str | Path,
        scheduler: Any = None,
        use_amp: bool = True,
        amp_dtype: torch.dtype = torch.float16,
        labels_in_forward: bool = False,
        early_stopping_patience: int | None = None,
        early_stopping_min_delta: float = 0.0,
        early_stopping_min_epochs: int = 1,
    ) -> None:
        self.model = model.to(device)
        self.criterion = criterion.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.use_amp = use_amp and device.type == "cuda"
        self.amp_dtype = amp_dtype
        self.use_grad_scaler = self.use_amp and amp_dtype == torch.float16
        self.labels_in_forward = labels_in_forward
        if early_stopping_patience is not None and early_stopping_patience <= 0:
            raise ValueError("early_stopping_patience must be positive")
        if early_stopping_min_delta < 0:
            raise ValueError("early_stopping_min_delta must be non-negative")
        if early_stopping_min_epochs <= 0:
            raise ValueError("early_stopping_min_epochs must be positive")
        self.early_stopping_patience = early_stopping_patience
        self.early_stopping_min_delta = early_stopping_min_delta
        self.early_stopping_min_epochs = early_stopping_min_epochs
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_grad_scaler)
        self.start_epoch = 1
        self.best_accuracy = -1.0
        self.early_stopping_best = -1.0
        self.epochs_without_improvement = 0
        self.history: list[dict[str, object]] = []

    def resume(self, checkpoint_path: str | Path) -> None:
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        if self.scheduler is not None and checkpoint.get("scheduler") is not None:
            self.scheduler.load_state_dict(checkpoint["scheduler"])
        if self.use_grad_scaler and checkpoint.get("scaler") is not None:
            self.scaler.load_state_dict(checkpoint["scaler"])
        self.start_epoch = int(checkpoint["epoch"]) + 1
        self.best_accuracy = float(checkpoint.get("best_val_accuracy", -1.0))
        self.early_stopping_best = float(
            checkpoint.get("early_stopping_best", self.best_accuracy)
        )
        self.epochs_without_improvement = int(
            checkpoint.get("epochs_without_improvement", 0)
        )
        history_path = Path(checkpoint_path).with_name("history.json")
        if history_path.is_file():
            import json

            self.history = json.loads(history_path.read_text(encoding="utf-8"))
        print(
            f"resumed={checkpoint_path} next_epoch={self.start_epoch} "
            f"best_val_accuracy={self.best_accuracy:.4f}"
        )

    def _logits(self, images: Tensor, labels: Tensor, training: bool) -> Tensor:
        if self.labels_in_forward and training:
            return self.model(images, labels)
        return self.model(images)

    def run_epoch(self, loader: DataLoader, *, training: bool) -> dict[str, float]:
        self.model.train(training)
        loss_sum = correct = samples = optimizer_steps = 0
        started = time.perf_counter()
        for images, labels in loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            if training:
                self.optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training), torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.use_amp,
            ):
                logits = self._logits(images, labels, training)
                loss = self.criterion(logits, labels)
            if training:
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss: {float(loss.detach())}")
                if self.use_grad_scaler:
                    previous_scale = self.scaler.get_scale()
                    self.scaler.scale(loss).backward()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    if self.scaler.get_scale() >= previous_scale:
                        optimizer_steps += 1
                else:
                    loss.backward()
                    self.optimizer.step()
                    optimizer_steps += 1
            batch_size = labels.numel()
            loss_sum += float(loss.detach()) * batch_size
            correct += int((logits.argmax(dim=1) == labels).sum())
            samples += batch_size
        return {
            "loss": loss_sum / samples,
            "accuracy": correct / samples,
            "samples": float(samples),
            "seconds": time.perf_counter() - started,
            "optimizer_steps": float(optimizer_steps),
        }

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int,
        *,
        metadata: dict[str, Any] | None = None,
        epoch_start_callback: Callable[[int], None] | None = None,
    ) -> list[dict[str, object]]:
        if self.start_epoch > epochs:
            raise ValueError(
                f"Checkpoint is already at epoch {self.start_epoch - 1}, beyond target {epochs}"
            )
        for epoch in range(self.start_epoch, epochs + 1):
            if epoch_start_callback is not None:
                epoch_start_callback(epoch)
            train_metrics = self.run_epoch(train_loader, training=True)
            val_metrics = self.run_epoch(val_loader, training=False)
            if train_metrics["optimizer_steps"] == 0:
                raise FloatingPointError(
                    "All AMP optimizer steps were skipped; lower the scale or disable AMP"
                )
            if self.scheduler is not None:
                self.scheduler.step()
            val_accuracy = val_metrics["accuracy"]
            is_best = val_accuracy > self.best_accuracy
            if is_best:
                self.best_accuracy = val_accuracy
            if val_accuracy > self.early_stopping_best + self.early_stopping_min_delta:
                self.early_stopping_best = val_accuracy
                self.epochs_without_improvement = 0
            else:
                self.epochs_without_improvement += 1
            record: dict[str, object] = {
                "epoch": epoch,
                "train": train_metrics,
                "val": val_metrics,
                "early_stopping": {
                    "best_val_accuracy": self.early_stopping_best,
                    "epochs_without_improvement": self.epochs_without_improvement,
                },
            }
            self.history.append(record)
            state = {
                "epoch": epoch,
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
                "scaler": self.scaler.state_dict() if self.use_grad_scaler else None,
                "best_val_accuracy": self.best_accuracy,
                "early_stopping_best": self.early_stopping_best,
                "epochs_without_improvement": self.epochs_without_improvement,
                "metadata": metadata or {},
            }
            if is_best:
                torch.save(state, self.checkpoint_dir / "best.pt")
            torch.save(state, self.checkpoint_dir / "last.pt")
            write_json(self.checkpoint_dir / "history.json", self.history)
            print(
                f"epoch={epoch}/{epochs} "
                f"train_loss={train_metrics['loss']:.4f} "
                f"train_acc={train_metrics['accuracy']:.4f} "
                f"val_loss={val_metrics['loss']:.4f} "
                f"val_acc={val_metrics['accuracy']:.4f}"
            )
            should_stop = (
                self.early_stopping_patience is not None
                and epoch >= self.early_stopping_min_epochs
                and self.epochs_without_improvement >= self.early_stopping_patience
            )
            if should_stop:
                print(
                    f"early_stopping epoch={epoch} best_val_accuracy="
                    f"{self.early_stopping_best:.4f} patience={self.early_stopping_patience}"
                )
                break
        return self.history
