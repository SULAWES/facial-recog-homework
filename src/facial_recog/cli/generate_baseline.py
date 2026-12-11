from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Literal

from PIL import Image

from facial_recog.core.config import load_runtime_config, project_path
from facial_recog.core.registry import ANONYMIZERS
from facial_recog.core.utils import write_json
from facial_recog.datasets.manifest import read_manifest
from facial_recog.datasets.transforms import resize_rgb, save_png
from facial_recog.models.anonymizer import baselines as _registered_baselines  # noqa: F401
from facial_recog.preprocessing.face_geometry import load_geometry, source_image_to_canvas

BASELINE_METHODS = ("gaussian", "mosaic")
MissingGeometry = Literal["error", "skip", "fallback"]


def _run_name(method: str, strength: float) -> str:
    value = f"{strength:g}".replace(".", "p")
    parameter = "sigma" if method == "gaussian" else "block"
    return f"{method}_{parameter}{value}"


def _configured_runs(
    config: dict[str, object],
    method: str | None,
    strength: float | None,
) -> list[tuple[str, float]]:
    if method is not None:
        if strength is None:
            raise ValueError("--strength is required when --method is provided")
        return [(method, strength)]
    if strength is not None:
        raise ValueError("--method is required when --strength is provided")
    methods = config["methods"]
    if not isinstance(methods, dict):  # Strict config validation should make this unreachable.
        raise TypeError("baseline methods must be a mapping")
    return [
        (configured_method, float(configured_strength))
        for configured_method, options in methods.items()
        for configured_strength in options["strengths"]
    ]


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
    canvas_size: tuple[int, int] = (256, 256),
) -> dict[str, object]:
    source_root = Path(input_root).resolve()
    destination_root = Path(output_root).resolve()
    geometry_base = Path(geometry_root).resolve()
    if missing_geometry not in ("error", "skip", "fallback"):
        raise ValueError(f"Unsupported missing-geometry policy: {missing_geometry}")
    if len(canvas_size) != 2:
        raise ValueError("canvas_size must contain width and height")
    canvas_width, canvas_height = canvas_size
    if canvas_width <= 0 or canvas_height <= 0:
        raise ValueError("canvas_size dimensions must be positive")
    if method not in BASELINE_METHODS:
        raise ValueError(f"Unsupported baseline method: {method}")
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
                geometry_canvas = tuple(int(value) for value in geometry.canvas_size)
                if geometry_canvas != canvas_size:
                    raise ValueError(
                        f"Geometry canvas size {geometry_canvas} does not match configured "
                        f"canvas size {canvas_size}: {relative_key}"
                    )
                canvas_rgb = source_image_to_canvas(rgb, geometry)
                face_mask = geometry.inner_face_mask
                mask_source = "cached_inner_face_mask"
            else:
                canvas_rgb = resize_rgb(rgb, (canvas_height, canvas_width))
            started = time.perf_counter()
            final_image = anonymizer.anonymize(
                canvas_rgb,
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
        "coordinate_space": "geometry_canvas",
        "canvas_size": [canvas_width, canvas_height],
        "missing_geometry": missing_geometry,
        "feather_radius": feather_radius,
        "png_compress_level": compress_level,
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
    parser.add_argument("--config", default="configs/anonymizer/baselines.yaml")
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--input", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--method", choices=BASELINE_METHODS, default=None)
    parser.add_argument("--strength", type=float, default=None)
    parser.add_argument("--manifest", default=None, help="Dataset splits.csv")
    parser.add_argument("--geometry-root", default=None, help="Per-image NPZ geometry root")
    parser.add_argument("--split", default=None)
    parser.add_argument(
        "--missing-geometry",
        choices=("error", "skip", "fallback"),
        default=None,
        help="Formal experiments should use error or a shared skip subset",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--feather-radius", type=float, default=None)
    parser.add_argument("--compress-level", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.project_root or Path.cwd()).resolve()
    config = load_runtime_config(project_path(args.config, root), "baseline")
    input_root = project_path(args.input or config["input_root"], root)
    output_root = project_path(args.output or config["output_root"], root)
    manifest_path = project_path(args.manifest or config["manifest"], root)
    geometry_root = project_path(args.geometry_root or config["geometry_root"], root)
    split = args.split or str(config["split"])
    missing_geometry = args.missing_geometry or str(config["missing_geometry"])
    mask = config["mask"]
    if not isinstance(mask, dict):
        raise TypeError("baseline mask must be a mapping")
    feather_radius = (
        args.feather_radius
        if args.feather_radius is not None
        else float(mask["feather_radius"])
    )
    compress_level = (
        args.compress_level
        if args.compress_level is not None
        else int(config["png_compress_level"])
    )
    runs = _configured_runs(config, args.method, args.strength)
    canvas_size = tuple(int(value) for value in config["canvas_size"])
    for method, strength in runs:
        destination = output_root if len(runs) == 1 and args.output else output_root / _run_name(
            method, strength
        )
        manifest = generate(
            input_root,
            destination,
            method=method,
            strength=strength,
            manifest_path=manifest_path,
            geometry_root=geometry_root,
            split=split,
            missing_geometry=missing_geometry,
            limit=args.limit,
            feather_radius=feather_radius,
            compress_level=compress_level,
            canvas_size=canvas_size,
        )
        print(
            f"{method} strength={strength:g}: generated {manifest['count']} images; "
            f"mean latency {manifest['mean_latency_ms']:.3f} ms"
        )


if __name__ == "__main__":
    main()
