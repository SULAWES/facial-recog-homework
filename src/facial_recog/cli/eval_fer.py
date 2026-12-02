from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from facial_recog.core.config import load_runtime_config, project_path
from facial_recog.core.utils import write_json
from facial_recog.datasets.torch_datasets import FER2013Dataset
from facial_recog.evaluation.classification import classification_report
from facial_recog.models.fer import ResNetCBAM


def evaluate(args: argparse.Namespace) -> dict[str, object]:
    root = Path(args.project_root or Path.cwd()).resolve()
    config = load_runtime_config(project_path(args.config, root), "fer")
    data_config = load_runtime_config(root / "configs/data.yaml", "data")["fer2013"]
    preprocessing = config["preprocessing"]
    dataset = FER2013Dataset(
        project_path(data_config["root"], root),
        project_path(data_config["manifest"], root),
        "test",
        input_size=int(config["model"]["input_size"][0]),
        augment=False,
        clahe_clip_limit=float(preprocessing["clahe_clip_limit"]),
        clahe_tile_grid_size=tuple(
            int(value) for value in preprocessing["clahe_tile_grid_size"]
        ),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
    )
    device = torch.device(args.device)
    model = ResNetCBAM(
        depth=int(config["model"]["depth"]),
        in_channels=int(config["model"]["in_channels"]),
        num_classes=int(config["model"]["num_classes"]),
        dropout=float(config["model"].get("dropout", 0.0)),
    ).to(device)
    checkpoint = torch.load(
        project_path(args.checkpoint, root), map_location=device, weights_only=False
    )
    model.load_state_dict(checkpoint["model"])
    model.eval()
    predictions: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    with torch.inference_mode():
        for images, batch_labels in loader:
            images = images.to(device, non_blocking=True)
            probabilities = model(images).softmax(dim=1)
            if args.tta:
                flipped = model(torch.flip(images, dims=(3,))).softmax(dim=1)
                probabilities = 0.5 * (probabilities + flipped)
            predictions.append(probabilities.argmax(dim=1).cpu().numpy())
            labels.append(batch_labels.numpy())
    report = classification_report(
        np.concatenate(labels),
        np.concatenate(predictions),
        int(config["model"]["num_classes"]),
    )
    report.update(
        {
            "experiment": config["experiment"],
            "split": "official_test",
            "samples": len(dataset),
            "tta_horizontal_flip": args.tta,
            "checkpoint_epoch": int(checkpoint["epoch"]),
            "checkpoint_best_val_accuracy": float(checkpoint["best_val_accuracy"]),
        }
    )
    write_json(project_path(args.output, root), report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate FER best checkpoint on official test")
    parser.add_argument("--config", default="configs/fer/scratch_r18_cbam.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/fer/scratch_r18_cbam/best.pt")
    parser.add_argument("--output", default="outputs/reports/fer/scratch_r18_cbam_test.json")
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--no-tta", action="store_false", dest="tta")
    parser.set_defaults(tta=True)
    return parser.parse_args()


def main() -> None:
    report = evaluate(parse_args())
    print(
        f"FER official test: accuracy={report['accuracy']:.4f} "
        f"macro_accuracy={report['macro_accuracy']:.4f} samples={report['samples']}"
    )


if __name__ == "__main__":
    main()
