from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from facial_recog.core.config import load_runtime_config, project_path
from facial_recog.core.utils import write_json
from facial_recog.datasets.generation_manifest import successful_paths
from facial_recog.datasets.manifest import ImageRecord, read_manifest, selected_indices
from facial_recog.datasets.transforms import align_five_points, as_rgb_array, clahe_gray, clip_box
from facial_recog.evaluation.classification import verification_scores
from facial_recog.evaluation.joint import (
    monotonic_decrease_summary,
    pareto_frontier_flags,
    plot_privacy_utility,
    write_joint_table,
)
from facial_recog.evaluation.privacy import (
    calibrate_far_threshold,
    closed_set_hits,
    paired_cosine,
)
from facial_recog.evaluation.utility import expression_consistency
from facial_recog.models.face_id import FaceIdentityArcFaceModel
from facial_recog.models.fer import build_fer_model
from facial_recog.preprocessing.face_geometry import (
    load_geometry,
    source_image_to_canvas,
    source_to_canvas_box,
    source_to_canvas_points,
)


class JointImageDataset(Dataset[tuple[Tensor, Tensor, int]]):
    def __init__(
        self,
        records: list[ImageRecord],
        image_root: str | Path,
        geometry_root: str | Path,
        *,
        anonymized: bool,
        identity_size: int,
        expression_size: int,
        canvas_size: tuple[int, int],
        identity_normalization: Literal["arcface", "imagenet"],
        clahe_clip_limit: float,
        clahe_tile_grid_size: tuple[int, int],
    ) -> None:
        self.records = records
        self.image_root = Path(image_root)
        self.geometry_root = Path(geometry_root)
        self.anonymized = anonymized
        self.identity_size = identity_size
        self.expression_size = expression_size
        self.canvas_size = canvas_size
        if identity_normalization not in ("arcface", "imagenet"):
            raise ValueError(
                f"Unsupported identity normalization: {identity_normalization}"
            )
        self.identity_normalization = identity_normalization
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_tile_grid_size = clahe_tile_grid_size

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, int]:
        record = self.records[index]
        relative = Path(record.path)
        image_relative = relative.with_suffix(".png") if self.anonymized else relative
        with Image.open(self.image_root / image_relative) as image:
            rgb = as_rgb_array(image)
        geometry = load_geometry(self.geometry_root / relative.with_suffix(".npz"))
        geometry_canvas = tuple(int(value) for value in geometry.canvas_size)
        if geometry_canvas != self.canvas_size:
            raise ValueError(
                f"Geometry canvas {geometry_canvas} does not match configured canvas "
                f"{self.canvas_size}: {relative}"
            )
        if self.anonymized:
            if (rgb.shape[1], rgb.shape[0]) != self.canvas_size:
                raise ValueError(
                    f"Anonymized image must use geometry canvas {self.canvas_size}: "
                    f"{image_relative} has {(rgb.shape[1], rgb.shape[0])}"
                )
            canvas_rgb = rgb
        else:
            canvas_rgb = source_image_to_canvas(rgb, geometry)
        canvas_five_points = source_to_canvas_points(geometry.five_points, geometry)
        aligned = align_five_points(
            canvas_rgb,
            canvas_five_points,
            self.identity_size,
        )
        identity = torch.from_numpy(np.ascontiguousarray(aligned.transpose(2, 0, 1)))
        identity = identity.float().div_(255.0)
        if self.identity_normalization == "arcface":
            identity = identity.sub_(0.5).div_(0.5)
        else:
            mean = identity.new_tensor((0.485, 0.456, 0.406))[:, None, None]
            std = identity.new_tensor((0.229, 0.224, 0.225))[:, None, None]
            identity = identity.sub_(mean).div_(std)
        canvas_box = source_to_canvas_box(geometry.face_box, geometry)
        x1, y1, x2, y2 = clip_box(canvas_box, self.canvas_size)
        gray = clahe_gray(
            canvas_rgb[y1:y2, x1:x2],
            size=(self.expression_size, self.expression_size),
            clip_limit=self.clahe_clip_limit,
            tile_grid_size=self.clahe_tile_grid_size,
        )
        expression = torch.from_numpy(np.ascontiguousarray(gray[None])).float()
        expression = expression.div_(127.5).sub_(1.0)
        return identity, expression, record.label


def _eligible_records(
    manifest: Path,
    geometry_root: Path,
    split: str,
    policy: Literal["error", "skip"],
    limit: int | None,
) -> tuple[list[ImageRecord], int]:
    records = read_manifest(manifest, split=split)
    available: list[ImageRecord] = []
    missing: list[ImageRecord] = []
    for record in records:
        geometry_path = geometry_root / Path(record.path).with_suffix(".npz")
        (available if geometry_path.is_file() else missing).append(record)
    if missing and policy == "error":
        raise FileNotFoundError(f"Missing geometry for {len(missing)} {split} samples")
    selected = available
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        selected = selected[:limit]
    if not selected:
        raise ValueError("No geometry-valid records available for joint evaluation")
    return selected, len(missing)


def _validate_run(
    run_root: Path,
    records: list[ImageRecord],
    *,
    require_exact_subset: bool,
    canvas_size: tuple[int, int],
) -> dict[str, Any]:
    manifest_path = run_root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing anonymization manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_splits = {record.split for record in records}
    if len(expected_splits) != 1:
        raise ValueError("Evaluation records must belong to one split")
    expected_split = next(iter(expected_splits))
    if (manifest.get("split") not in (None, expected_split)
            or (expected_split == "val" and manifest.get("split") != "val")):
        raise ValueError("Anonymization manifest split differs from evaluation split")
    if manifest.get("coordinate_space") != "geometry_canvas":
        raise ValueError(f"Run {run_root.name} is not on the geometry canvas")
    if tuple(manifest.get("canvas_size", ())) != canvas_size:
        raise ValueError(
            f"Run {run_root.name} canvas {manifest.get('canvas_size')} does not match "
            f"{canvas_size}"
        )
    successful = successful_paths(manifest, run_root)
    expected = {record.path for record in records}
    if manifest.get("method") == "geoanon" and require_exact_subset:
        if [i["input"] for i in manifest["items"]] != [r.path for r in records]:
            raise ValueError("GeoAnon sample order differs from expected records")
    subset_mismatch = successful != expected if require_exact_subset else not expected <= successful
    if subset_mismatch:
        missing = sorted(expected - successful)[:5]
        extra = sorted(successful - expected)[:5]
        raise ValueError(
            f"Run {run_root.name} does not match the common subset; "
            f"missing={missing} extra={extra}"
        )
    for record in records:
        output = run_root / Path(record.path).with_suffix(".png")
        if not output.is_file():
            raise FileNotFoundError(f"Manifest output is missing: {output}")
    return manifest


def _extract(
    identity_model: FaceIdentityArcFaceModel,
    expression_model: torch.nn.Module,
    dataset: JointImageDataset,
    *,
    batch_size: int,
    workers: int,
    device: torch.device,
    tta: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=device.type == "cuda",
    )
    features: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    with torch.inference_mode():
        for identity, expression, batch_labels in loader:
            identity = identity.to(device, non_blocking=True)
            expression = expression.to(device, non_blocking=True)
            features.append(identity_model.embed(identity).cpu().numpy())
            expression_probabilities = expression_model(expression).softmax(dim=1)
            if tta:
                flipped = expression_model(torch.flip(expression, dims=(3,))).softmax(dim=1)
                expression_probabilities = 0.5 * (expression_probabilities + flipped)
            probabilities.append(expression_probabilities.cpu().numpy())
            labels.append(batch_labels.numpy())
    return np.concatenate(features), np.concatenate(probabilities), np.concatenate(labels)


def _row(
    *,
    name: str,
    method: str,
    strength: float,
    labels: np.ndarray,
    features: np.ndarray,
    original_features: np.ndarray,
    probabilities: np.ndarray,
    original_probabilities: np.ndarray,
    gallery: np.ndarray,
    gallery_labels: np.ndarray,
    topk: tuple[int, ...],
    threshold: float,
    confidence_thresholds: tuple[float, ...],
    active_threshold: float,
    latency: float,
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray, dict[str, np.ndarray]]:
    hits = closed_set_hits(features, labels, gallery, gallery_labels, topk=topk)
    closed = {key: float(values.mean()) for key, values in hits.items()}
    cosines = paired_cosine(original_features, features)
    utility = expression_consistency(
        original_probabilities,
        probabilities,
        confidence_thresholds=confidence_thresholds,
        active_threshold=active_threshold,
    )
    details: dict[str, Any] = {
        "run": name,
        "method": method,
        "strength": strength,
        "samples": len(labels),
        "privacy": {
            "closed_set": closed,
            "paired_cosine_mean": float(cosines.mean()),
            "paired_tar_at_val_far": float(np.mean(cosines >= threshold)),
            "threshold": threshold,
        },
        "utility": utility,
        "mean_latency_ms": latency,
    }
    flattened: dict[str, Any] = {
        "run": name,
        "method": method,
        "strength": strength,
        "samples": len(labels),
        "identity_top1": closed.get("top1", float("nan")),
        "identity_top5": closed.get("top5", float("nan")),
        "paired_cosine_mean": float(cosines.mean()),
        "paired_tar_at_val_far": float(np.mean(cosines >= threshold)),
        "ecr": utility["ecr"],
        "macro_ecr": utility["macro_ecr"],
        "mean_js_divergence": utility["mean_js_divergence"],
        "active_expression_classes": utility["anonymized"]["active_classes_at_threshold"],
        "expression_entropy": utility["anonymized"]["entropy"],
        "mean_latency_ms": latency,
        "pareto": False,
    }
    return details, flattened, cosines, hits


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    root = Path(args.project_root or Path.cwd()).resolve()
    config = load_runtime_config(project_path(args.config, root), "joint_eval")
    data_config = config["data"]
    original_root = project_path(data_config["original_root"], root)
    manifest_path = project_path(data_config["manifest"], root)
    geometry_root = project_path(data_config["geometry_root"], root)
    records, missing_geometry = _eligible_records(
        manifest_path,
        geometry_root,
        str(data_config["split"]),
        str(data_config["missing_geometry"]),  # type: ignore[arg-type]
        args.limit,
    )
    if selection := getattr(args, "selection", None):
        indices = selected_indices(project_path(selection, root), records)
        records = [records[i] for i in indices]
    canvas_size = tuple(int(value) for value in data_config["canvas_size"])
    models_config = config["models"]
    identity_runtime = models_config["identity"]
    expression_runtime = models_config["expression"]
    identity_config = load_runtime_config(
        project_path(identity_runtime["config"], root), "face_id"
    )
    expression_config = load_runtime_config(
        project_path(expression_runtime["config"], root), "fer"
    )
    device = torch.device(args.device)
    identity_model = FaceIdentityArcFaceModel(
        embedding_dim=int(identity_config["model"]["embedding_dim"]),
        num_classes=int(identity_config["model"]["num_classes"]),
        scale=float(identity_config["loss"]["scale"]),
        margin=float(identity_config["loss"]["margin"]),
    ).to(device)
    identity_checkpoint = torch.load(
        project_path(identity_runtime["checkpoint"], root),
        map_location=device,
        weights_only=False,
    )
    identity_model.load_state_dict(identity_checkpoint["model"])
    identity_model.eval()
    expression_model = build_fer_model(expression_config["model"]).to(device)
    expression_checkpoint = torch.load(
        project_path(expression_runtime["checkpoint"], root),
        map_location=device,
        weights_only=False,
    )
    expression_model.load_state_dict(expression_checkpoint["model"])
    expression_model.eval()

    preprocessing = expression_config["preprocessing"]
    common_dataset_options = {
        "geometry_root": geometry_root,
        "identity_size": int(identity_config["model"]["input_size"][0]),
        "identity_normalization": str(identity_config["model"]["normalization"]),
        "expression_size": int(expression_config["model"]["input_size"][0]),
        "canvas_size": canvas_size,
        "clahe_clip_limit": float(preprocessing["clahe_clip_limit"]),
        "clahe_tile_grid_size": tuple(
            int(value) for value in preprocessing["clahe_tile_grid_size"]
        ),
    }
    val_records, val_missing_geometry = _eligible_records(
        manifest_path,
        geometry_root,
        "val",
        "skip",
        None,
    )
    val_data = JointImageDataset(
        records=val_records,
        image_root=original_root,
        anonymized=False,
        **common_dataset_options,
    )
    val_loader = DataLoader(
        val_data,
        batch_size=int(identity_runtime["batch_size"]),
        shuffle=False,
        num_workers=int(identity_runtime["workers"]),
        pin_memory=device.type == "cuda",
    )
    val_features: list[np.ndarray] = []
    val_labels: list[np.ndarray] = []
    with torch.inference_mode():
        for images, _, batch_labels in val_loader:
            val_features.append(identity_model.embed(images.to(device)).cpu().numpy())
            val_labels.append(batch_labels.numpy())
    val_positive, val_negative = verification_scores(
        np.concatenate(val_features), np.concatenate(val_labels)
    )
    far_target = float(config["privacy"]["far_target"])
    threshold = calibrate_far_threshold(val_negative, far_target)
    gallery = identity_model.head.weight.detach().cpu().numpy()
    gallery_labels = np.arange(len(gallery))
    dataset_options = {
        "records": records,
        **common_dataset_options,
    }
    original_dataset = JointImageDataset(
        image_root=original_root, anonymized=False, **dataset_options
    )
    inference_batch_size = min(
        int(identity_runtime["batch_size"]), int(expression_runtime["batch_size"])
    )
    original_features, original_probabilities, labels = _extract(
        identity_model,
        expression_model,
        original_dataset,
        batch_size=inference_batch_size,
        workers=max(int(identity_runtime["workers"]), int(expression_runtime["workers"])),
        device=device,
        tta=bool(expression_runtime["tta_horizontal_flip"]),
    )
    topk = tuple(int(value) for value in config["privacy"]["topk"])
    confidence_thresholds = tuple(
        float(value) for value in config["utility"]["confidence_thresholds"]
    )
    active_threshold = float(config["utility"]["active_class_threshold"])
    original_details, original_row, _, original_hits = _row(
        name="original",
        method="original",
        strength=0.0,
        labels=labels,
        features=original_features,
        original_features=original_features,
        probabilities=original_probabilities,
        original_probabilities=original_probabilities,
        gallery=gallery,
        gallery_labels=gallery_labels,
        topk=topk,
        threshold=threshold,
        confidence_thresholds=confidence_thresholds,
        active_threshold=active_threshold,
        latency=0.0,
    )
    details = [original_details]
    rows = [original_row]
    predictions = {
        "paths": np.asarray([record.path for record in records]),
        "labels": labels,
        "original_features": original_features,
        "original_probabilities": original_probabilities,
        **{f"original_{key}_hits": values for key, values in original_hits.items()},
    }
    generated_strengths: dict[str, list[float]] = {"cgan": [], "controlnet": []}
    generated_cosines: dict[str, list[np.ndarray]] = {"cgan": [], "controlnet": []}
    anonymized_root = project_path(config["anonymized"]["root"], root)
    for run_name in config["anonymized"]["runs"]:
        run_root = anonymized_root / run_name
        manifest = _validate_run(
            run_root,
            records,
            require_exact_subset=args.limit is None,
            canvas_size=canvas_size,
        )
        run_dataset = JointImageDataset(
            image_root=run_root, anonymized=True, **dataset_options
        )
        features, probabilities, run_labels = _extract(
            identity_model,
            expression_model,
            run_dataset,
            batch_size=inference_batch_size,
            workers=max(
                int(identity_runtime["workers"]), int(expression_runtime["workers"])
            ),
            device=device,
            tta=bool(expression_runtime["tta_horizontal_flip"]),
        )
        if not np.array_equal(labels, run_labels):
            raise ValueError(f"Label order changed in anonymized run {run_name}")
        run_details, run_row, run_cosines, hits = _row(
            name=run_name,
            method=str(manifest["method"]),
            strength=float(manifest["strength"]),
            labels=labels,
            features=features,
            original_features=original_features,
            probabilities=probabilities,
            original_probabilities=original_probabilities,
            gallery=gallery,
            gallery_labels=gallery_labels,
            topk=topk,
            threshold=threshold,
            confidence_thresholds=confidence_thresholds,
            active_threshold=active_threshold,
            latency=float(manifest["mean_latency_ms"]),
        )
        details.append(run_details)
        rows.append(run_row)
        if getattr(args, "predictions", None):
            predictions[run_name + "_cosine"] = run_cosines
            predictions[run_name + "_probabilities"] = probabilities
            predictions.update({f"{run_name}_{key}_hits": values for key, values in hits.items()})
        method = str(manifest["method"])
        if method in generated_strengths:
            generated_strengths[method].append(float(manifest["strength"]))
            generated_cosines[method].append(run_cosines)
    anonymized_rows = rows[1:]
    for row, flag in zip(anonymized_rows, pareto_frontier_flags(anonymized_rows), strict=True):
        row["pareto"] = flag
    for detail, row in zip(details[1:], anonymized_rows, strict=True):
        detail["pareto"] = row["pareto"]
    strength_monotonicity = {
        method: monotonic_decrease_summary(
            np.asarray(generated_strengths[method]),
            np.stack(generated_cosines[method]),
        )
        for method in generated_strengths
        if len(generated_strengths[method]) >= 3
    }
    alpha_monotonicity = strength_monotonicity.get("cgan")
    output = config["output"]
    if getattr(args, "predictions", None):
        prediction_path = project_path(args.predictions, root)
        if prediction_path.exists():
            raise FileExistsError(f"Prediction arrays already exist: {prediction_path}")
        prediction_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(prediction_path, **predictions)
    write_joint_table(project_path(output["table"], root), rows)
    plot_privacy_utility(project_path(output["plot"], root), rows)
    report: dict[str, Any] = {
        "experiment": config["experiment"],
        "split": str(data_config["split"]),
        "samples": len(records),
        "missing_geometry": missing_geometry,
        "coordinate_space": "geometry_canvas",
        "canvas_size": list(canvas_size),
        "identity_checkpoint_epoch": int(identity_checkpoint["epoch"]),
        "expression_checkpoint_epoch": int(expression_checkpoint["epoch"]),
        "inference_batch_size": inference_batch_size,
        "far_calibration": {
            "split": "val",
            "evaluated_on_calibration_set": data_config["split"] == "val",
            "target": far_target,
            "threshold": threshold,
            "coordinate_space": "geometry_canvas",
            "missing_geometry": val_missing_geometry,
            "val_positive_pairs": len(val_positive),
            "val_negative_pairs": len(val_negative),
            "observed_far": float(np.mean(val_negative >= threshold)),
        },
        "runs": details,
        "pareto_runs": [row["run"] for row in anonymized_rows if row["pareto"]],
        "alpha_monotonicity": alpha_monotonicity,
        "strength_monotonicity": strength_monotonicity,
        "table": str(project_path(output["table"], root)),
        "plot": str(project_path(output["plot"], root)),
    }
    write_json(project_path(output["report"], root), report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate final anonymized PNGs with frozen identity and expression models"
    )
    parser.add_argument("--config", default="configs/eval/joint_pareto.yaml")
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--limit", type=int, default=None)
    subset.add_argument("--selection", help="Ordered JSON subset with full_index and input paths")
    parser.add_argument("--predictions", default=None, help="Save per-image evaluation arrays")
    return parser.parse_args()


def main() -> None:
    report = evaluate(parse_args())
    print(
        f"joint evaluation: samples={report['samples']} runs={len(report['runs']) - 1} "
        f"pareto={','.join(report['pareto_runs'])}"
    )


if __name__ == "__main__":
    main()
