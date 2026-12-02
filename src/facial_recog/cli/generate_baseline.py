from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Literal

from PIL import Image

from facial_recog.core.registry import ANONYMIZERS
from facial_recog.core.utils import write_json
from facial_recog.datasets.manifest import read_manifest
from facial_recog.datasets.transforms import save_png
from facial_recog.models.anonymizer import baselines as _registered_baselines  # noqa: F401
from facial_recog.preprocessing.face_geometry import canvas_raster_to_source, load_geometry

MissingGeometry = Literal["error", "skip", "fallback"]


def _manifest_paths(
    input_root: Path,
    manifest_path: str | Path,
    split: str,
) -> list[tuple[Path, Path]]:
    selected: list[tuple[Path, Path]] = []
    for record in read_manifest(manifest_path, split=split):
        relative = Path(record.path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Manifest path must stay within input root: {record.path}")
        source = input_root / relative
        if not source.is_file():
            raise FileNotFoundError(f"Manifest image is missing: {source}")
        selected.append((source, relative))
    if not selected:
        raise ValueError(f"No {split!r} records found in {manifest_path}")
    return selected


def generate(
    input_root: str | Path,
    output_root: str | Path,
    *,
    method: str,
    strength: float,
    manifest_path: str | Path,
    geometry_root: str | Path,
    split: str = "test",
    missing_geometry: MissingGeometry = "error",
    limit: int | None = None,
    feather_radius: float = 5.0,
    compress_level: int = 3,
) -> dict[str, object]:
    source_root = Path(input_root).resolve()
    destination_root = Path(output_root).resolve()
    geometry_base = Path(geometry_root).resolve()
    if missing_geometry not in ("error", "skip", "fallback"):
        raise ValueError(f"Unsupported missing-geometry policy: {missing_geometry}")
    anonymizer = ANONYMIZERS.build(
        method,
        feather_radius=feather_radius,
        allow_fallback_ellipse=missing_geometry == "fallback",
    )
    paths = _manifest_paths(source_root, manifest_path, split)
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        paths = paths[:limit]
    jobs: list[tuple[Path, Path, Path | None]] = []
    items: list[dict[str, object]] = []
    for source, relative in paths:
        geometry_path = geometry_base / relative.with_suffix(".npz")
        if geometry_path.is_file():
            jobs.append((source, relative, geometry_path))
        elif missing_geometry == "error":
            raise FileNotFoundError(f"Missing face geometry: {geometry_path}")
        elif missing_geometry == "skip":
            items.append(
                {
                    "input": relative.as_posix(),
                    "status": "skipped_missing_geometry",
                    "mask_source": "missing",
                }
            )
        else:
            jobs.append((source, relative, None))
    for source, relative, geometry_path in jobs:
        relative_key = relative.as_posix()
        output_relative = relative.with_suffix(".png")
        with Image.open(source) as image:
            rgb = image.convert("RGB")
            face_mask = None
            mask_source = "fallback_ellipse"
            if geometry_path is not None:
                geometry = load_geometry(geometry_path)
                if tuple(int(value) for value in geometry.source_size) != rgb.size:
                    raise ValueError(
                        f"Geometry source size {tuple(geometry.source_size)} does not match "
                        f"image size {rgb.size}: {relative_key}"
                    )
                face_mask = canvas_raster_to_source(geometry.inner_face_mask, geometry)
                mask_source = "cached_inner_face_mask"
            started = time.perf_counter()
            final_image = anonymizer.anonymize(
                rgb,
                strength=strength,
                face_mask=face_mask,
            )
            elapsed_ms = (time.perf_counter() - started) * 1000.0
        save_png(final_image, destination_root / output_relative, compress_level=compress_level)
        items.append(
            {
                "input": relative_key,
                "output": output_relative.as_posix(),
                "status": "ok",
                "latency_ms": elapsed_ms,
                "mask_source": mask_source,
            }
        )
    latencies = [float(item["latency_ms"]) for item in items if item["status"] == "ok"]
    manifest: dict[str, object] = {
        "schema_version": 2,
        "method": method,
        "strength": strength,
        "input_manifest": str(Path(manifest_path).resolve()),
        "split": split,
        "geometry_root": str(geometry_base),
        "missing_geometry": missing_geometry,
        "image_format": "png",
        "lossless": True,
        "selected_count": len(paths),
        "count": len(jobs),
        "skipped_missing_geometry": sum(
            item["status"] == "skipped_missing_geometry" for item in items
        ),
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
    parser.add_argument("--manifest", required=True, help="Dataset splits.csv")
    parser.add_argument("--geometry-root", required=True, help="Per-image NPZ geometry root")
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--missing-geometry",
        choices=("error", "skip", "fallback"),
        default="error",
        help="Formal experiments should use error or a shared skip subset",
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
        manifest_path=args.manifest,
        geometry_root=args.geometry_root,
        split=args.split,
        missing_geometry=args.missing_geometry,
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
