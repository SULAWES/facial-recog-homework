from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from facial_recog.core.config import load_runtime_config, project_path
from facial_recog.core.utils import write_json
from facial_recog.datasets.torch_datasets import FaceIdentityDataset
from facial_recog.evaluation.classification import verification_scores
from facial_recog.evaluation.privacy import (
    calibrate_far_threshold,
    closed_set_topk,
    verification_at_threshold,
)
from facial_recog.models.face_id import FaceIdentityArcFaceModel


def _extract(
    model: FaceIdentityArcFaceModel,
    dataset: FaceIdentityDataset,
    *,
    batch_size: int,
    workers: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )
    features: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    with torch.inference_mode():
        for images, batch_labels in loader:
            features.append(model.embed(images.to(device, non_blocking=True)).cpu().numpy())
            labels.append(batch_labels.numpy())
    return np.concatenate(features), np.concatenate(labels)


def evaluate(args: argparse.Namespace) -> dict[str, object]:
    root = Path(args.project_root or Path.cwd()).resolve()
    config = load_runtime_config(project_path(args.config, root), "face_id")
    data_config = load_runtime_config(root / "configs/data.yaml", "data")["pins"]
    dataset_options = {
        "root": project_path(data_config["root"], root),
        "manifest": project_path(data_config["manifest"], root),
        "geometry_root": project_path(args.geometry_root, root),
        "input_size": int(config["model"]["input_size"][0]),
        "normalization": str(config["model"]["normalization"]),
        "augment": False,
        "missing_geometry": "skip",
    }
    val_data = FaceIdentityDataset(split="val", **dataset_options)
    test_data = FaceIdentityDataset(split="test", **dataset_options)
    device = torch.device(args.device)
    model = FaceIdentityArcFaceModel(
        embedding_dim=int(config["model"]["embedding_dim"]),
        num_classes=int(config["model"]["num_classes"]),
        scale=float(config["loss"]["scale"]),
        margin=float(config["loss"]["margin"]),
    ).to(device)
    checkpoint = torch.load(
        project_path(args.checkpoint, root), map_location=device, weights_only=False
    )
    model.load_state_dict(checkpoint["model"])
    model.eval()
    val_features, val_labels = _extract(
        model, val_data, batch_size=args.batch_size, workers=args.workers, device=device
    )
    test_features, test_labels = _extract(
        model, test_data, batch_size=args.batch_size, workers=args.workers, device=device
    )
    gallery = model.head.weight.detach().cpu().numpy()
    gallery_labels = np.arange(len(gallery))
    closed_set = closed_set_topk(
        test_features, test_labels, gallery, gallery_labels, topk=(1, 5)
    )
    val_positive, val_negative = verification_scores(val_features, val_labels)
    threshold = calibrate_far_threshold(val_negative, far_target=args.far_target)
    test_positive, test_negative = verification_scores(test_features, test_labels, seed=20261203)
    verification = verification_at_threshold(test_positive, test_negative, threshold)
    report: dict[str, object] = {
        "experiment": config["experiment"],
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "checkpoint_best_val_accuracy": float(checkpoint["best_val_accuracy"]),
        "test_samples": len(test_data),
        "test_missing_geometry": test_data.missing_geometry_count,
        "val_samples": len(val_data),
        "val_missing_geometry": val_data.missing_geometry_count,
        "closed_set": closed_set,
        "verification": {
            **verification,
            "far_target": args.far_target,
            "val_negative_pairs": len(val_negative),
            "val_positive_pairs": len(val_positive),
            "test_negative_pairs": len(test_negative),
            "test_positive_pairs": len(test_positive),
            "test_positive_cosine_mean": float(test_positive.mean()),
            "test_negative_cosine_mean": float(test_negative.mean()),
        },
    }
    write_json(project_path(args.output, root), report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate face-ID best checkpoint on Pins test")
    parser.add_argument("--config", default="configs/face_id/scratch_r50.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/face_id/scratch_r50/best.pt")
    parser.add_argument("--geometry-root", default="data/processed/pins/geometry")
    parser.add_argument("--output", default="outputs/reports/face_id/scratch_r50_test.json")
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--far-target", type=float, default=0.01)
    return parser.parse_args()


def main() -> None:
    report = evaluate(parse_args())
    closed = report["closed_set"]
    verification = report["verification"]
    print(
        f"Pins test: top1={closed['top1']:.4f} top5={closed['top5']:.4f} "
        f"TAR@FAR={verification['far_target']:.2%}: {verification['tar']:.4f} "
        f"observed_FAR={verification['far']:.4f}"
    )


if __name__ == "__main__":
    main()
