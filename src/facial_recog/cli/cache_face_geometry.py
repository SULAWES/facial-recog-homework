from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from facial_recog.core.utils import write_json
from facial_recog.preprocessing.face_geometry import (
    MediaPipeFaceLandmarker,
    geometry_from_landmarks,
    save_geometry,
)
from facial_recog.preprocessing.splits import image_paths

_WORKER_DETECTOR: MediaPipeFaceLandmarker | None = None
_WORKER_BOX_EXPAND_RATIO = 0.08


def _initialize_worker(model_asset: str, box_expand_ratio: float) -> None:
    global _WORKER_BOX_EXPAND_RATIO, _WORKER_DETECTOR
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    _WORKER_BOX_EXPAND_RATIO = box_expand_ratio
    _WORKER_DETECTOR = MediaPipeFaceLandmarker(model_asset)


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
        _initialize_worker(str(model_asset), box_expand_ratio)
        try:
            items.extend(_process_one(job) for job in tqdm(jobs, desc="face geometry"))
        finally:
            if _WORKER_DETECTOR is not None:
                _WORKER_DETECTOR.close()
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_initialize_worker,
            initargs=(str(model_asset), box_expand_ratio),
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
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-asset", required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--box-expand-ratio", type=float, default=0.08)
    parser.add_argument("--workers", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = cache_geometry(
        args.input,
        args.output,
        args.model_asset,
        limit=args.limit,
        overwrite=args.overwrite,
        box_expand_ratio=args.box_expand_ratio,
        workers=args.workers,
    )
    print(
        f"Processed {report['count']}: {report['successes']} ok, "
        f"{report['failures']} no-face, {report['skipped']} skipped"
    )


if __name__ == "__main__":
    main()
