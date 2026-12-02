from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from facial_recog.core.config import load_runtime_config, project_path
from facial_recog.core.utils import seed_everything
from facial_recog.datasets.torch_datasets import FER2013Dataset
from facial_recog.models.fer import EffectiveNumberCrossEntropy, build_fer_model
from facial_recog.trainers import ClassificationTrainer


def train(args: argparse.Namespace) -> None:
    root = Path(args.project_root or Path.cwd()).resolve()
    config = load_runtime_config(project_path(args.config, root), "fer")
    data_config = load_runtime_config(root / "configs/data.yaml", "data")["fer2013"]
    seed_everything(int(config["seed"]))
    limit = args.limit
    augmentation = config.get("augmentation", {})
    preprocessing = config["preprocessing"]
    preprocessing_options = {
        "clahe_clip_limit": float(preprocessing["clahe_clip_limit"]),
        "clahe_tile_grid_size": tuple(
            int(value) for value in preprocessing["clahe_tile_grid_size"]
        ),
    }
    train_data = FER2013Dataset(
        project_path(data_config["root"], root),
        project_path(data_config["manifest"], root),
        "train",
        input_size=int(config["model"]["input_size"][0]),
        augment=True,
        random_erasing_probability=float(
            augmentation.get("random_erasing_probability", 0.25)
        ),
        horizontal_flip_probability=float(
            augmentation.get("horizontal_flip_probability", 0.5)
        ),
        translation_ratio=float(augmentation.get("translation_ratio", 0.0)),
        limit=limit,
        **preprocessing_options,
    )
    val_data = FER2013Dataset(
        project_path(data_config["root"], root),
        project_path(data_config["manifest"], root),
        "val",
        input_size=int(config["model"]["input_size"][0]),
        augment=False,
        limit=limit,
        **preprocessing_options,
    )
    batch_size = args.batch_size or int(config["batch_size"])
    loader_options = {
        "batch_size": batch_size,
        "num_workers": args.workers,
        "pin_memory": torch.cuda.is_available(),
    }
    train_loader = DataLoader(train_data, shuffle=True, drop_last=False, **loader_options)
    val_loader = DataLoader(val_data, shuffle=False, drop_last=False, **loader_options)
    model = build_fer_model(
        config["model"],
        initialize_pretrained=config["model"]["weights"] != "none",
    )
    criterion = EffectiveNumberCrossEntropy(
        train_data.class_counts,
        beta=float(config["loss"]["beta"]),
        label_smoothing=float(config["loss"]["label_smoothing"]),
    )
    optimizer_config = config["optimizer"]
    if optimizer_config["name"] == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=float(optimizer_config["lr"]),
            momentum=float(optimizer_config["momentum"]),
            weight_decay=float(optimizer_config["weight_decay"]),
        )
    else:
        optimizer = torch.optim.AdamW(
            [
                {
                    "params": model.backbone.parameters(),
                    "lr": float(optimizer_config["backbone_lr"]),
                },
                {
                    "params": [
                        parameter
                        for name, parameter in model.named_parameters()
                        if not name.startswith("backbone.")
                    ],
                    "lr": float(optimizer_config["head_lr"]),
                },
            ],
            weight_decay=float(optimizer_config["weight_decay"]),
        )
    epochs = args.epochs or int(config["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    trainer = ClassificationTrainer(
        model,
        criterion,
        optimizer,
        scheduler=scheduler,
        device=torch.device(args.device),
        checkpoint_dir=project_path(args.checkpoint_dir, root),
        use_amp=not args.no_amp,
        amp_dtype={"fp16": torch.float16, "bf16": torch.bfloat16}[
            config.get("precision", "fp16")
        ],
        early_stopping_patience=config.get("early_stopping", {}).get("patience"),
        early_stopping_min_delta=float(
            config.get("early_stopping", {}).get("min_delta", 0.0)
        ),
        early_stopping_min_epochs=int(
            config.get("early_stopping", {}).get("min_epochs", 1)
        ),
    )
    if args.resume:
        trainer.resume(project_path(args.resume, root))
    freeze_backbone_epochs = int(config["fine_tuning"]["freeze_backbone_epochs"])

    def set_backbone_state(epoch: int) -> None:
        trainable = epoch > freeze_backbone_epochs
        if hasattr(model, "set_backbone_trainable"):
            model.set_backbone_trainable(trainable)
        elif not trainable:
            raise ValueError("Configured FER model does not support backbone freezing")
        print(f"backbone_trainable={trainable}")

    trainer.fit(
        train_loader,
        val_loader,
        epochs,
        metadata={"experiment": config["experiment"], "config": str(args.config)},
        epoch_start_callback=set_backbone_state,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a FER classification experiment")
    parser.add_argument("--config", default="configs/fer/scratch_r18_cbam.yaml")
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--checkpoint-dir", default="checkpoints/fer/scratch_r18_cbam")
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
