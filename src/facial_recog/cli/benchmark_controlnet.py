from __future__ import annotations

import argparse
import csv
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from facial_recog.core.config import load_runtime_config, project_path
from facial_recog.core.utils import write_json
from facial_recog.datasets.anonymizer import AnonymizationDataset
from facial_recog.datasets.transforms import save_png
from facial_recog.models.anonymizer.cgan import compose_inner_face
from facial_recog.models.anonymizer.controlnet import ControlNetInpainter, diffusion_dtype


def _summary(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean_ms": float(array.mean()),
        "p50_ms": float(np.quantile(array, 0.50)),
        "p95_ms": float(np.quantile(array, 0.95)),
        "throughput_per_second": float(1000.0 / array.mean()),
    }


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _indices(samples: int, batch_size: int, batches: int) -> list[list[int]]:
    return [
        [((number * batch_size) + offset) % samples for offset in range(batch_size)]
        for number in range(batches)
    ]


def _stack(items: list[dict[str, Tensor | str]], indices: list[int], key: str) -> Tensor:
    return torch.stack([items[index][key] for index in indices])  # type: ignore[list-item]


def _write_table(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = (
        "run",
        "method",
        "strength",
        "batch_size",
        "device",
        "compute_mean_ms",
        "compute_p50_ms",
        "compute_p95_ms",
        "compute_throughput_per_second",
        "pipeline_mean_ms",
        "pipeline_p50_ms",
        "pipeline_p95_ms",
        "pipeline_throughput_per_second",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row[field] for field in fields} for row in rows)


@torch.inference_mode()
def benchmark(args: argparse.Namespace) -> dict[str, Any]:
    root = Path(args.project_root or Path.cwd()).resolve()
    config = load_runtime_config(project_path(args.config, root), "controlnet")
    data_config = load_runtime_config(root / "configs/data.yaml", "data")["pins"]
    data = config["data"]
    composition = config["composition"]
    device = torch.device(args.device)
    dataset = AnonymizationDataset(
        project_path(data_config["root"], root),
        project_path(data_config["manifest"], root),
        "test",
        geometry_root=project_path(args.geometry_root, root),
        canvas_size=tuple(int(value) for value in data["canvas_size"]),
        missing_geometry="skip",
        augment=False,
        horizontal_flip_probability=0.0,
        mask_feather_radius=float(composition["mask_feather_radius"]),
        contour_dilation=int(composition["contour_dilation"]),
        organ_condition_size=(
            tuple(data["diffusion_size"]) if data.get("condition_mode") == "organs" else None
        ),
        limit=args.samples,
    )
    preloaded = [dataset[index] for index in range(len(dataset))]
    checkpoint = project_path(
        args.checkpoint or Path(config["output"]["checkpoint_dir"]) / "best", root
    )
    model = config["model"]
    sampling = config["sampling"]
    conditioning_scale = (
        float(args.conditioning_scale)
        if args.conditioning_scale is not None
        else float(sampling["controlnet_conditioning_scale"])
    )
    if conditioning_scale < 0:
        raise ValueError("conditioning_scale must be non-negative")
    runtime = ControlNetInpainter(
        project_path(model["pretrained_model_path"], root),
        checkpoint / "controlnet",
        device=device,
        dtype=diffusion_dtype(str(config["precision"])),
        prompt=str(model["prompt"]),
        negative_prompt=str(model["negative_prompt"]),
        diffusion_size=tuple(int(value) for value in data["diffusion_size"]),
        num_inference_steps=int(sampling["num_inference_steps"]),
        guidance_scale=float(sampling["guidance_scale"]),
        conditioning_scale=conditioning_scale,
        eta=float(sampling["eta"]),
        control_guidance_end=float(sampling.get("control_guidance_end", 1.0)),
    )
    compression = int(config["output"]["png_compress_level"])

    def forward(items: list[dict[str, Tensor | str]], indices: list[int]) -> Tensor:
        original = _stack(items, indices, "image").to(device)
        hard_mask = _stack(items, indices, "mask").to(device)
        soft_mask = _stack(items, indices, "soft_mask").to(device)
        contour = _stack(items, indices, "contour").to(device)
        generators = [
            torch.Generator(device=device.type).manual_seed(int(config["seed"]) + index)
            for index in indices
        ]
        prediction = runtime.generate(
            original,
            hard_mask,
            contour,
            strength=args.strength,
            generators=generators,
        )
        return compose_inner_face(
            prediction,
            original,
            soft_mask,
            align_color=bool(composition["align_color"]),
        )

    rows: list[dict[str, Any]] = []
    for batch_size in args.batch_sizes:
        batches = _indices(
            len(preloaded), batch_size, args.warmup_batches + args.measured_batches
        )
        for indices in batches[: args.warmup_batches]:
            forward(preloaded, indices)
        compute_values: list[float] = []
        for indices in batches[args.warmup_batches :]:
            _synchronize(device)
            started = time.perf_counter()
            forward(preloaded, indices)
            _synchronize(device)
            compute_values.append((time.perf_counter() - started) * 1000.0 / batch_size)

        pipeline_values: list[float] = []
        pipeline_indices = _indices(len(dataset), batch_size, args.pipeline_batches)
        with tempfile.TemporaryDirectory(prefix="fr_controlnet_latency_") as temporary:
            temporary_root = Path(temporary)
            for number, indices in enumerate(pipeline_indices):
                _synchronize(device)
                started = time.perf_counter()
                loaded = [dataset[index] for index in indices]
                images = forward(loaded, list(range(len(loaded))))
                arrays = images.mul(255).round().byte().cpu().permute(0, 2, 3, 1).numpy()
                for offset, image in enumerate(arrays):
                    save_png(
                        image,
                        temporary_root / f"batch_{number:03d}" / f"{offset:03d}.png",
                        compression,
                    )
                _synchronize(device)
                pipeline_values.append(
                    (time.perf_counter() - started) * 1000.0 / batch_size
                )
        compute = _summary(compute_values)
        pipeline = _summary(pipeline_values)
        rows.append(
            {
                "run": "controlnet",
                "method": "controlnet",
                "strength": args.strength,
                "batch_size": batch_size,
                "device": str(device),
                **{f"compute_{key}": value for key, value in compute.items()},
                **{f"pipeline_{key}": value for key, value in pipeline.items()},
            }
        )
    report: dict[str, Any] = {
        "experiment": "M2-Core-2-ControlNet-v1-latency",
        "checkpoint": str(checkpoint),
        "strength": args.strength,
        "controlnet_conditioning_scale": conditioning_scale,
        "samples_preloaded": len(preloaded),
        "warmup_batches": args.warmup_batches,
        "measured_batches": args.measured_batches,
        "pipeline_batches": args.pipeline_batches,
        "pipeline_scope": "decode + geometry preprocessing + model + lossless PNG disk write",
        "rows": rows,
    }
    table = project_path(args.table, root)
    report_path = project_path(args.output, root)
    _write_table(table, rows)
    report["table"] = str(table)
    write_json(report_path, report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark M2-Core-2 ControlNet latency")
    parser.add_argument("--config", default="configs/anonymizer/controlnet_v1.yaml")
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--geometry-root", default="data/processed/pins/geometry")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--strength", type=float, default=1.0)
    parser.add_argument("--conditioning-scale", type=float, default=None)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--warmup-batches", type=int, default=3)
    parser.add_argument("--measured-batches", type=int, default=10)
    parser.add_argument("--pipeline-batches", type=int, default=5)
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 8])
    parser.add_argument(
        "--output", default="outputs/reports/quality/m2_core2_controlnet_v1_latency.json"
    )
    parser.add_argument(
        "--table", default="outputs/reports/quality/m2_core2_controlnet_v1_latency.csv"
    )
    return parser.parse_args()


def main() -> None:
    report = benchmark(parse_args())
    print(f"ControlNet latency benchmark: rows={len(report['rows'])}")


if __name__ == "__main__":
    main()
