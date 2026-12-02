from __future__ import annotations

import argparse
from itertools import chain
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from facial_recog.core.config import load_runtime_config, project_path
from facial_recog.core.utils import seed_everything
from facial_recog.datasets.torch_datasets import FaceIdentityDataset
from facial_recog.models.face_id import FaceIdentityArcFaceModel
from facial_recog.trainers import ClassificationTrainer


def _build_optimizer(
    model: FaceIdentityArcFaceModel,
    config: dict[str, object],
) -> torch.optim.Optimizer:
    if config["name"] == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=float(config["lr"]),
            momentum=float(config["momentum"]),
            weight_decay=float(config["weight_decay"]),
        )
    return torch.optim.AdamW(
        [
            {
                "params": model.backbone.backbone.parameters(),
                "lr": float(config["backbone_lr"]),
            },
            {
                "params": chain(
                    model.backbone.embedding.parameters(),
                    model.head.parameters(),
                ),
                "lr": float(config["head_lr"]),
            },
        ],
        weight_decay=float(config["weight_decay"]),
    )


def train(args: argparse.Namespace) -> None:
    root = Path(args.project_root or Path.cwd()).resolve()
    config = load_runtime_config(project_path(args.config, root), "face_id")
    data_config = load_runtime_config(root / "configs/data.yaml", "data")["pins"]
    seed_everything(int(config["seed"]))
    dataset_options = {
        "geometry_root": project_path(args.geometry_root, root) if args.geometry_root else None,
        "input_size": int(config["model"]["input_size"][0]),
        "normalization": str(config["model"]["normalization"]),
        "missing_geometry": "unaligned" if args.allow_unaligned else args.missing_geometry,
        "limit": args.limit,
    }
    train_data = FaceIdentityDataset(
        project_path(data_config["root"], root),
        project_path(data_config["manifest"], root),
        "train",
        augment=True,
        **dataset_options,
    )
    val_data = FaceIdentityDataset(
        project_path(data_config["root"], root),
        project_path(data_config["manifest"], root),
        "val",
        augment=False,
        **dataset_options,
    )
    print(
        f"face-id samples: train={len(train_data)} val={len(val_data)}; "
        f"missing geometry skipped/fallback train={train_data.missing_geometry_count} "
        f"val={val_data.missing_geometry_count}"
    )
    batch_size = args.batch_size or int(config["batch_size"])
    loader_options = {
        "batch_size": batch_size,
        "num_workers": args.workers,
        "pin_memory": torch.cuda.is_available(),
    }
    train_loader = DataLoader(train_data, shuffle=True, drop_last=False, **loader_options)
    val_loader = DataLoader(val_data, shuffle=False, drop_last=False, **loader_options)
    model = FaceIdentityArcFaceModel(
        embedding_dim=int(config["model"]["embedding_dim"]),
        num_classes=int(config["model"]["num_classes"]),
        scale=float(config["loss"]["scale"]),
        margin=float(config["loss"]["margin"]),
        pretrained_weights=str(config["model"]["weights"]),
    )
    optimizer = _build_optimizer(model, config["optimizer"])
    epochs = args.epochs or int(config["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    trainer = ClassificationTrainer(
        model,
        nn.CrossEntropyLoss(),
        optimizer,
        scheduler=scheduler,
        device=torch.device(args.device),
        checkpoint_dir=project_path(args.checkpoint_dir, root),
        use_amp=not args.no_amp,
        amp_dtype={"fp16": torch.float16, "bf16": torch.bfloat16}[
            config.get("precision", "bf16")
        ],
        labels_in_forward=True,
    )
    if args.resume:
        trainer.resume(project_path(args.resume, root))
    target_margin = float(config["loss"]["margin"])
    warmup_epochs = int(config["loss"].get("margin_warmup_epochs", 0))
    freeze_backbone_epochs = int(config["fine_tuning"]["freeze_backbone_epochs"])

    def set_epoch_margin(epoch: int) -> None:
        if warmup_epochs <= 1:
            margin = target_margin
        else:
            margin = target_margin * min(1.0, (epoch - 1) / (warmup_epochs - 1))
        model.head.set_margin(margin)
        feature_extractor_trainable = epoch > freeze_backbone_epochs
        model.set_feature_extractor_trainable(feature_extractor_trainable)
        print(
            f"arcface_margin={margin:.4f} "
            f"feature_extractor_trainable={feature_extractor_trainable}"
        )

    trainer.fit(
        train_loader,
        val_loader,
        epochs,
        metadata={"experiment": config["experiment"], "config": str(args.config)},
        epoch_start_callback=set_epoch_margin,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a face-ID ArcFace experiment")
    parser.add_argument("--config", default="configs/face_id/scratch_r50.yaml")
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--geometry-root", default="data/processed/pins/geometry")
    parser.add_argument("--allow-unaligned", action="store_true")
    parser.add_argument(
        "--missing-geometry",
        choices=("skip", "error"),
        default="skip",
        help="How formal training handles samples without a MediaPipe cache",
    )
    parser.add_argument("--checkpoint-dir", default="checkpoints/face_id/scratch_r50")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="Per-split smoke-test limit")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument(
        "--resume", default=None, help="Checkpoint path; epochs remains total target"
    )
    return parser.parse_args()


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()
