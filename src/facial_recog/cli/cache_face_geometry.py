from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from facial_recog.core.config import load_runtime_config, project_path
from facial_recog.core.utils import write_json
from facial_recog.preprocessing.face_geometry import (
    MediaPipeFaceLandmarker,
    geometry_from_landmarks,
    save_geometry,
)
from facial_recog.preprocessing.splits import image_paths

_WORKER_DETECTOR: MediaPipeFaceLandmarker | None = None
_WORKER_BOX_EXPAND_RATIO = 0.08
_WORKER_CANVAS_SIZE = (256, 256)


def _initialize_worker(
    model_asset: str,
    box_expand_ratio: float,
    canvas_size: tuple[int, int],
    min_face_detection_confidence: float,
    min_face_presence_confidence: float,
) -> None:
    global _WORKER_BOX_EXPAND_RATIO, _WORKER_CANVAS_SIZE, _WORKER_DETECTOR
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    _WORKER_BOX_EXPAND_RATIO = box_expand_ratio
    _WORKER_CANVAS_SIZE = canvas_size
    _WORKER_DETECTOR = MediaPipeFaceLandmarker(
        model_asset,
        min_face_detection_confidence=min_face_detection_confidence,
        min_face_presence_confidence=min_face_presence_confidence,
    )


def _process_one(job: tuple[str, str, str]) -> dict[str, object]:
    source_value, destination_value, relative = job
    if _WORKER_DETECTOR is None:
        raise RuntimeError("Face-landmarker worker was not initialized")
    source = Path(source_value)
    destination = Path(destination_value)
    started = time.perf_counter()
    try:
        with Image.open(source) as image:
            rgb = image.convert("RGB")
            landmarks = _WORKER_DETECTOR.detect(rgb)
            image_size = rgb.size
        if landmarks is None:
            return {"input": relative, "status": "no_face"}
        geometry = geometry_from_landmarks(
            landmarks,
            image_size,
            canvas_size=_WORKER_CANVAS_SIZE,
            box_expand_ratio=_WORKER_BOX_EXPAND_RATIO,
        )
        save_geometry(geometry, destination)
        return {
            "input": relative,
            "output": Path(relative).with_suffix(".npz").as_posix(),
            "status": "ok",
            "latency_ms": (time.perf_counter() - started) * 1000.0,
            "face_box": geometry.face_box.tolist(),
        }
    except Exception as exc:  # Preserve batch progress and record the exact failed sample.
        return {"input": relative, "status": "error", "error": repr(exc)}


def cache_geometry(
    input_root: str | Path,
    output_root: str | Path,
    model_asset: str | Path,
    *,
    limit: int | None = None,
    overwrite: bool = False,
    box_expand_ratio: float = 0.08,
    canvas_size: tuple[int, int] = (256, 256),
    min_face_detection_confidence: float = 0.5,
    min_face_presence_confidence: float = 0.5,
    workers: int = 1,
) -> dict[str, object]:
    source_root = Path(input_root).resolve()
    destination_root = Path(output_root).resolve()
    paths = image_paths(source_root)
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        paths = paths[:limit]
    if workers <= 0:
        raise ValueError("workers must be positive")
    if box_expand_ratio < 0:
        raise ValueError("box_expand_ratio must be non-negative")
    if len(canvas_size) != 2 or any(value <= 0 for value in canvas_size):
        raise ValueError("canvas_size must contain two positive integers")
    for name, value in (
        ("min_face_detection_confidence", min_face_detection_confidence),
        ("min_face_presence_confidence", min_face_presence_confidence),
    ):
        if not 0 <= value <= 1:
            raise ValueError(f"{name} must be within [0, 1]")
    items: list[dict[str, object]] = []
    jobs: list[tuple[str, str, str]] = []
    started_total = time.perf_counter()
    for source in paths:
        relative = source.relative_to(source_root)
        destination = destination_root / relative.with_suffix(".npz")
        if destination.exists() and not overwrite:
            items.append({"input": relative.as_posix(), "status": "skipped"})
        else:
            jobs.append((str(source), str(destination), relative.as_posix()))

    if workers == 1:
        _initialize_worker(
            str(model_asset),
            box_expand_ratio,
            canvas_size,
            min_face_detection_confidence,
            min_face_presence_confidence,
        )
        try:
            items.extend(_process_one(job) for job in tqdm(jobs, desc="face geometry"))
        finally:
            if _WORKER_DETECTOR is not None:
                _WORKER_DETECTOR.close()
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_initialize_worker,
            initargs=(
                str(model_asset),
                box_expand_ratio,
                canvas_size,
                min_face_detection_confidence,
                min_face_presence_confidence,
            ),
        ) as pool:
            items.extend(
                tqdm(
                    pool.map(_process_one, jobs, chunksize=8),
                    total=len(jobs),
                    desc="face geometry",
                )
            )
    items.sort(key=lambda item: str(item["input"]))
    statuses: dict[str, int] = {}
    for item in items:
        status = str(item["status"])
        statuses[status] = statuses.get(status, 0) + 1
    report: dict[str, object] = {
        "schema_version": 1,
        "input_root": str(source_root),
        "count": len(paths),
        "workers": workers,
        "canvas_size": list(canvas_size),
        "box_expand_ratio": box_expand_ratio,
        "min_face_detection_confidence": min_face_detection_confidence,
        "min_face_presence_confidence": min_face_presence_confidence,
        "successes": statuses.get("ok", 0),
        "failures": statuses.get("no_face", 0) + statuses.get("error", 0),
        "skipped": statuses.get("skipped", 0),
        "statuses": statuses,
        "elapsed_seconds": time.perf_counter() - started_total,
        "items": items,
    }
    write_json(destination_root / "manifest.json", report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cache MediaPipe geometry for face images")
    parser.add_argument("--config", default="configs/preprocess/face_geometry.yaml")
    parser.add_argument("--project-root", default=None)
    parser.add_argument(
        "--dataset", default=None, help="Dataset key declared under config.datasets"
    )
    parser.add_argument("--input", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--model-asset", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--box-expand-ratio", type=float, default=None)
    parser.add_argument("--canvas-size", type=int, nargs=2, default=None, metavar=("W", "H"))
    parser.add_argument("--min-face-detection-confidence", type=float, default=None)
    parser.add_argument("--min-face-presence-confidence", type=float, default=None)
    parser.add_argument("--workers", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.project_root or Path.cwd()).resolve()
    config = load_runtime_config(project_path(args.config, root), "face_geometry")
    datasets = config["datasets"]
    if not isinstance(datasets, dict):
        raise TypeError("face_geometry datasets must be a mapping")
    dataset = datasets.get(args.dataset) if args.dataset is not None else None
    if dataset is not None and not isinstance(dataset, dict):
        raise TypeError(f"face_geometry dataset {args.dataset!r} must be a mapping")
    if args.dataset is not None and dataset is None:
        raise ValueError(
            f"Unknown geometry dataset {args.dataset!r}; choose from {sorted(datasets)}"
        )
    input_value = args.input or (dataset and dataset["input_root"])
    output_value = args.output or (dataset and dataset["output_root"])
    if input_value is None or output_value is None:
        raise ValueError("Provide --dataset or both --input and --output")
    canvas_size = tuple(args.canvas_size or config["canvas_size"])
    report = cache_geometry(
        project_path(input_value, root),
        project_path(output_value, root),
        project_path(args.model_asset or config["model_asset"], root),
        limit=args.limit,
        overwrite=args.overwrite,
        box_expand_ratio=(
            args.box_expand_ratio
            if args.box_expand_ratio is not None
            else float(config["face_box_expand"])
        ),
        canvas_size=(int(canvas_size[0]), int(canvas_size[1])),
        min_face_detection_confidence=(
            args.min_face_detection_confidence
            if args.min_face_detection_confidence is not None
            else float(config["min_face_detection_confidence"])
        ),
        min_face_presence_confidence=(
            args.min_face_presence_confidence
            if args.min_face_presence_confidence is not None
            else float(config["min_face_presence_confidence"])
        ),
        workers=args.workers,
    )
    print(
        f"Processed {report['count']}: {report['successes']} ok, "
        f"{report['failures']} no-face, {report['skipped']} skipped"
    )


if __name__ == "__main__":
    main()
