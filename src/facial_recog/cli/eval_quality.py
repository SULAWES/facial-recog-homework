from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from PIL import Image

from facial_recog.cli.cache_face_geometry import cache_geometry
from facial_recog.core.config import load_runtime_config, project_path
from facial_recog.core.utils import write_json
from facial_recog.datasets.generation_manifest import successful_paths
from facial_recog.datasets.manifest import ImageRecord, read_manifest
from facial_recog.datasets.transforms import save_png
from facial_recog.preprocessing.face_geometry import load_geometry, source_image_to_canvas


def _eligible_records(
    manifest: Path,
    geometry_root: Path,
    split: str,
    policy: Literal["error", "skip"],
) -> tuple[list[ImageRecord], int]:
    records = read_manifest(manifest, split=split)
    available: list[ImageRecord] = []
    missing: list[ImageRecord] = []
    for record in records:
        geometry_path = geometry_root / Path(record.path).with_suffix(".npz")
        (available if geometry_path.is_file() else missing).append(record)
    if missing and policy == "error":
        raise FileNotFoundError(f"Missing geometry for {len(missing)} {split} samples")
    if not available:
        raise ValueError("No geometry-valid records available for quality evaluation")
    return available, len(missing)


def _materialize_reference(
    records: list[ImageRecord],
    original_root: Path,
    geometry_root: Path,
    destination_root: Path,
    canvas_size: tuple[int, int],
) -> None:
    expected = {Path(record.path).with_suffix(".png").as_posix() for record in records}
    existing = {p.relative_to(destination_root).as_posix()
                for p in destination_root.rglob("*.png")}
    if existing - expected:
        raise ValueError("Reference cache contains images outside the evaluation subset")
    for record in records:
        relative = Path(record.path)
        destination = destination_root / relative.with_suffix(".png")
        if destination.is_file():
            with Image.open(destination) as cached:
                if cached.size != canvas_size:
                    raise ValueError(f"Cached reference has wrong size: {destination}")
            continue
        geometry = load_geometry(geometry_root / relative.with_suffix(".npz"))
        if tuple(int(value) for value in geometry.canvas_size) != canvas_size:
            raise ValueError(f"Geometry canvas mismatch for reference: {relative}")
        with Image.open(original_root / relative) as image:
            canvas = source_image_to_canvas(image, geometry)
        save_png(canvas, destination, compress_level=3)
    write_json(
        destination_root / "manifest.json",
        {
            "schema_version": 1,
            "split": records[0].split,
            "coordinate_space": "geometry_canvas",
            "canvas_size": list(canvas_size),
            "count": len(records),
            "items": [Path(record.path).with_suffix(".png").as_posix() for record in records],
        },
    )


def _validate_run(
    run_root: Path,
    records: list[ImageRecord],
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
        raise ValueError(f"Run is not on the geometry canvas: {run_root}")
    if tuple(manifest.get("canvas_size", ())) != canvas_size:
        raise ValueError(f"Run canvas does not match {canvas_size}: {run_root}")
    expected = {record.path for record in records}
    successful = successful_paths(manifest, run_root)
    if successful != expected:
        raise ValueError(
            f"Run sample set mismatch: {run_root}; "
            f"missing={sorted(expected - successful)[:5]} "
            f"extra={sorted(successful - expected)[:5]}"
        )
    for record in records:
        image_path = run_root / Path(record.path).with_suffix(".png")
        if not image_path.is_file():
            raise FileNotFoundError(f"Manifest output is missing: {image_path}")
    return manifest


def _fid_folder_statistics(
    folder: Path,
    feature_model: Any,
    *,
    device: torch.device,
    batch_size: int,
    workers: int,
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    try:
        from cleanfid import fid
    except ImportError as exc:
        raise RuntimeError(
            "Clean-FID is optional; install the project with the 'eval' extra"
        ) from exc
    features = fid.get_folder_features(
        str(folder),
        model=feature_model,
        num_workers=workers,
        batch_size=batch_size,
        device=device,
        mode=mode,
        description=f"FID {folder.name}",
        verbose=True,
    )
    return np.mean(features, axis=0), np.cov(features, rowvar=False)


def _fid_distance(
    reference: tuple[np.ndarray, np.ndarray],
    candidate: tuple[np.ndarray, np.ndarray],
    *,
    epsilon: float = 1e-6,
) -> float:
    try:
        from scipy import linalg
    except ImportError as exc:
        raise RuntimeError("Clean-FID requires SciPy for the Fréchet distance") from exc
    mean_left, covariance_left = reference
    mean_right, covariance_right = candidate
    difference = mean_left - mean_right
    covariance_mean = linalg.sqrtm(covariance_left.dot(covariance_right))
    if not np.isfinite(covariance_mean).all():
        offset = np.eye(covariance_left.shape[0]) * epsilon
        covariance_mean = linalg.sqrtm(
            (covariance_left + offset).dot(covariance_right + offset)
        )
    if np.iscomplexobj(covariance_mean):
        maximum_imaginary = float(np.max(np.abs(np.diagonal(covariance_mean).imag)))
        if maximum_imaginary > 1e-3:
            raise ValueError(
                f"FID covariance square root has imaginary component {maximum_imaginary}"
            )
        covariance_mean = covariance_mean.real
    return float(
        difference.dot(difference)
        + np.trace(covariance_left)
        + np.trace(covariance_right)
        - 2.0 * np.trace(covariance_mean)
    )


def _write_table(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "run",
        "method",
        "strength",
        "samples",
        "clean_fid",
        "face_detection_rate",
        "face_detection_failures",
    )
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row[field] for field in fields} for row in rows)


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    root = Path(args.project_root or Path.cwd()).resolve()
    config = load_runtime_config(project_path(args.config, root), "quality_eval")
    data = config["data"]
    original_root = project_path(data["original_root"], root)
    manifest_path = project_path(data["manifest"], root)
    geometry_root = project_path(data["geometry_root"], root)
    records, missing_geometry = _eligible_records(
        manifest_path,
        geometry_root,
        str(data["split"]),
        str(data["missing_geometry"]),  # type: ignore[arg-type]
    )
    canvas_size = tuple(int(value) for value in data["canvas_size"])
    reference_root = project_path(data["reference_cache"], root)
    _materialize_reference(
        records,
        original_root,
        geometry_root,
        reference_root,
        canvas_size,
    )
    detection = config["detection"]
    detection_cache = project_path(detection["cache_root"], root)
    fid_config = config["fid"]
    fid_device = torch.device(str(args.device or fid_config["device"]))
    try:
        from cleanfid import fid
    except ImportError as exc:
        raise RuntimeError(
            "Clean-FID is optional; install the project with the 'eval' extra"
        ) from exc
    feature_model = fid.build_feature_extractor(
        str(fid_config["mode"]),
        fid_device,
        use_dataparallel=False,
    )
    print("quality reference: extracting Clean-FID features once")
    reference_statistics = _fid_folder_statistics(
        reference_root,
        feature_model,
        device=fid_device,
        batch_size=int(fid_config["batch_size"]),
        workers=int(fid_config["workers"]),
        mode=str(fid_config["mode"]),
    )
    run_results: list[dict[str, Any]] = []
    for run_config in config["runs"]:
        run_root = project_path(run_config["root"], root)
        manifest = _validate_run(run_root, records, canvas_size)
        if "geoanon" in (manifest.get("method"), run_config["method"]) and (
            manifest.get("method"), manifest.get("strength")
        ) != (run_config["method"], run_config["strength"]):
            raise ValueError("Quality evaluation disagrees with GeoAnon manifest")
        print(f"quality run={run_config['name']}: Clean-FID")
        candidate_statistics = _fid_folder_statistics(
            run_root,
            feature_model,
            device=fid_device,
            batch_size=int(fid_config["batch_size"]),
            workers=int(fid_config["workers"]),
            mode=str(fid_config["mode"]),
        )
        clean_fid = _fid_distance(reference_statistics, candidate_statistics)
        print(f"quality run={run_config['name']}: face re-detection")
        detection_report = cache_geometry(
            run_root,
            detection_cache / str(run_config["name"]),
            project_path(detection["model_asset"], root),
            box_expand_ratio=float(detection["face_box_expand"]),
            canvas_size=canvas_size,
            min_face_detection_confidence=float(detection["min_face_detection_confidence"]),
            min_face_presence_confidence=float(detection["min_face_presence_confidence"]),
            workers=int(detection["workers"]),
        )
        detected = int(detection_report["successes"]) + int(detection_report["skipped"])
        failures = int(detection_report["failures"])
        failure_items = [
            item
            for item in detection_report["items"]
            if item["status"] in ("no_face", "error")
        ]
        run_results.append(
            {
                "run": str(run_config["name"]),
                "method": str(run_config["method"]),
                "strength": float(run_config["strength"]),
                "samples": len(records),
                "clean_fid": clean_fid,
                "face_detection_rate": detected / len(records),
                "face_detection_failures": failures,
                "failure_examples": failure_items[: int(detection["failure_examples"])],
            }
        )
        print(
            f"quality run={run_config['name']}: fid={clean_fid:.3f} "
            f"detection={detected}/{len(records)}"
        )
    output = config["output"]
    table_path = project_path(output["table"], root)
    _write_table(table_path, run_results)
    report: dict[str, Any] = {
        "experiment": config["experiment"],
        "split": str(data["split"]),
        "samples": len(records),
        "missing_geometry": missing_geometry,
        "coordinate_space": "geometry_canvas",
        "canvas_size": list(canvas_size),
        "reference_cache": str(reference_root),
        "runs": run_results,
        "table": str(table_path),
    }
    write_json(project_path(output["report"], root), report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate anonymized image quality and detection")
    parser.add_argument("--config", default="configs/eval/quality.yaml")
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    report = evaluate(parse_args())
    print(f"quality evaluation: samples={report['samples']} runs={len(report['runs'])}")


if __name__ == "__main__":
    main()
