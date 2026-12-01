from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

from PIL import Image

from facial_recog.core.registry import ANONYMIZERS
from facial_recog.core.utils import write_json
from facial_recog.datasets.transforms import save_png
from facial_recog.models.anonymizer import baselines as _registered_baselines  # noqa: F401
from facial_recog.preprocessing.splits import image_paths


def _load_boxes(path: str | Path | None) -> dict[str, tuple[int, int, int, int]]:
    if path is None:
        return {}
    boxes: dict[str, tuple[int, int, int, int]] = {}
    with Path(path).open("r", newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            boxes[row["path"]] = tuple(
                int(round(float(row[key]))) for key in ("x1", "y1", "x2", "y2")
            )
    return boxes


def generate(
    input_root: str | Path,
    output_root: str | Path,
    *,
    method: str,
    strength: float,
    boxes_path: str | Path | None = None,
    limit: int | None = None,
    feather_radius: float = 5.0,
    compress_level: int = 3,
) -> dict[str, object]:
    source_root = Path(input_root).resolve()
    destination_root = Path(output_root).resolve()
    boxes = _load_boxes(boxes_path)
    anonymizer = ANONYMIZERS.build(method, feather_radius=feather_radius)
    paths = image_paths(source_root)
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        paths = paths[:limit]
    items: list[dict[str, object]] = []
    for source in paths:
        relative = source.relative_to(source_root)
        relative_key = relative.as_posix()
        output_relative = relative.with_suffix(".png")
        with Image.open(source) as image:
            rgb = image.convert("RGB")
            started = time.perf_counter()
            final_image = anonymizer.anonymize(
                rgb,
                strength=strength,
                face_box=boxes.get(relative_key),
            )
            elapsed_ms = (time.perf_counter() - started) * 1000.0
        save_png(final_image, destination_root / output_relative, compress_level=compress_level)
        items.append(
            {
                "input": relative_key,
                "output": output_relative.as_posix(),
                "latency_ms": elapsed_ms,
                "box_source": (
                    "locked_original_detection" if relative_key in boxes else "fallback_ellipse"
                ),
            }
        )
    latencies = [float(item["latency_ms"]) for item in items]
    manifest: dict[str, object] = {
        "schema_version": 1,
        "method": method,
        "strength": strength,
        "image_format": "png",
        "lossless": True,
        "count": len(items),
        "mean_latency_ms": sum(latencies) / len(latencies) if latencies else 0.0,
        "items": items,
    }
    write_json(destination_root / "manifest.json", manifest)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate final PNGs for an M2-Core-0 baseline")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--method", choices=ANONYMIZERS.names(), required=True)
    parser.add_argument("--strength", type=float, required=True)
    parser.add_argument(
        "--boxes", default=None, help="CSV with path,x1,y1,x2,y2 from original images"
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--feather-radius", type=float, default=5.0)
    parser.add_argument("--compress-level", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = generate(
        args.input,
        args.output,
        method=args.method,
        strength=args.strength,
        boxes_path=args.boxes,
        limit=args.limit,
        feather_radius=args.feather_radius,
        compress_level=args.compress_level,
    )
    print(
        f"Generated {manifest['count']} images; "
        f"mean latency {manifest['mean_latency_ms']:.3f} ms"
    )


if __name__ == "__main__":
    main()
