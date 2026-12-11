from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from facial_recog.core.config import load_runtime_config, project_path
from facial_recog.core.utils import seed_everything, write_json
from facial_recog.datasets.anonymizer import AnonymizationDataset
from facial_recog.datasets.manifest import selected_indices
from facial_recog.datasets.transforms import save_png
from facial_recog.models.anonymizer.cgan import compose_inner_face
from facial_recog.models.anonymizer.controlnet import (
    ControlNetInpainter,
    diffusion_dtype,
    strength_run_name,
)


@torch.inference_mode()
def generate(args: argparse.Namespace) -> list[dict[str, Any]]:
    root = Path(args.project_root or Path.cwd()).resolve()
    config = load_runtime_config(project_path(args.config, root), "controlnet")
    seed = int(config["seed"])
    seed_everything(seed, deterministic=False)
    device = torch.device(args.device)
    dtype = diffusion_dtype(str(config["precision"]))
    data_config = load_runtime_config(root / "configs/data.yaml", "data")["pins"]
    data = config["data"]
    composition = config["composition"]
    dataset = AnonymizationDataset(
        project_path(args.input or data_config["root"], root),
        project_path(args.manifest or data_config["manifest"], root),
        args.split,
        geometry_root=project_path(args.geometry_root, root),
        canvas_size=tuple(int(value) for value in data["canvas_size"]),
        missing_geometry=args.missing_geometry,
        augment=False,
        horizontal_flip_probability=0.0,
        mask_feather_radius=float(composition["mask_feather_radius"]),
        contour_dilation=int(composition["contour_dilation"]),
        organ_condition_size=(
            tuple(data["diffusion_size"]) if data.get("condition_mode") == "organs" else None
        ),
        limit=args.limit,
    )
    selection = getattr(args, "selection", None)
    indices = (
        selected_indices(project_path(selection, root), dataset.records)
        if selection else range(len(dataset))
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=indices,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    checkpoint_root = project_path(
        args.checkpoint or Path(config["output"]["checkpoint_dir"]) / "best", root
    )
    controlnet_path = checkpoint_root / "controlnet"
    metadata_path = checkpoint_root / "metadata.json"
    if not controlnet_path.is_dir():
        raise FileNotFoundError(f"ControlNet checkpoint is missing: {controlnet_path}")
    checkpoint_metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.is_file()
        else {}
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
        controlnet_path,
        device=device,
        dtype=dtype,
        prompt=str(model["prompt"]),
        negative_prompt=str(model["negative_prompt"]),
        diffusion_size=tuple(int(value) for value in data["diffusion_size"]),
        num_inference_steps=int(sampling["num_inference_steps"]),
        guidance_scale=float(sampling["guidance_scale"]),
        conditioning_scale=conditioning_scale,
        eta=float(sampling["eta"]),
        control_guidance_end=float(sampling.get("control_guidance_end", 1.0)),
    )
    strengths = args.strengths or [float(value) for value in sampling["strengths"]]
    if any(value < 0 or value > 1 for value in strengths):
        raise ValueError("All ControlNet strengths must be within [0, 1]")
    output_root = project_path(args.output or config["output"]["inference_root"], root)
    manifests: list[dict[str, Any]] = []
    for strength in strengths:
        run_root = output_root / strength_run_name(strength)
        if run_root.exists() and any(run_root.iterdir()) and not args.overwrite:
            raise FileExistsError(f"Output run is not empty: {run_root}")
        items: list[dict[str, Any]] = []
        sample_offset = 0
        for batch in tqdm(loader, desc=f"ControlNet strength={strength:g}"):
            original = batch["image"].to(device, non_blocking=True)
            hard_mask = batch["mask"].to(device, non_blocking=True)
            soft_mask = batch["soft_mask"].to(device, non_blocking=True)
            contour = batch["contour"].to(device, non_blocking=True)
            paths = list(batch["path"])
            full_indices = indices[sample_offset : sample_offset + len(original)]
            generators = [
                torch.Generator(device=device.type).manual_seed(seed + full_index)
                for full_index in full_indices
            ]
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            prediction = runtime.generate(
                original,
                hard_mask,
                contour,
                strength=float(strength),
                generators=generators,
            )
            final = compose_inner_face(
                prediction,
                original,
                soft_mask,
                align_color=bool(composition["align_color"]),
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            latency_ms = (time.perf_counter() - started) * 1000.0 / len(original)
            images = final.clamp(0.0, 1.0).mul(255).round().byte().cpu()
            images = images.permute(0, 2, 3, 1).numpy()
            for path_value, image, full_index in zip(paths, images, full_indices, strict=True):
                relative = Path(path_value).with_suffix(".png")
                save_png(
                    image,
                    run_root / relative,
                    compress_level=int(config["output"]["png_compress_level"]),
                )
                items.append(
                    {
                        "input": path_value,
                        "full_index": full_index,
                        "seed": seed + full_index,
                        "output": relative.as_posix(),
                        "status": "ok",
                        "latency_ms": latency_ms,
                        "mask_source": "cached_inner_face_mask",
                    }
                )
            sample_offset += len(original)
        latencies = [float(item["latency_ms"]) for item in items]
        manifest: dict[str, Any] = {
            "schema_version": 2,
            "method": "controlnet",
            "strength": float(strength),
            "checkpoint": str(controlnet_path),
            "checkpoint_epoch": checkpoint_metadata.get("epoch"),
            "pretrained_model_path": str(project_path(model["pretrained_model_path"], root)),
            "input_manifest": str(project_path(args.manifest or data_config["manifest"], root)),
            "split": args.split,
            "coordinate_space": "geometry_canvas",
            "canvas_size": [int(value) for value in data["canvas_size"]],
            "condition_mode": data.get("condition_mode", "contour"),
            "diffusion_size": [int(value) for value in data["diffusion_size"]],
            "selected_count": len(indices),
            "count": len(items),
            "skipped_missing_geometry": dataset.missing_geometry_count,
            "mean_latency_ms": sum(latencies) / len(latencies),
            "zero_strength_mode": "original_bypass",
            "num_inference_steps": int(sampling["num_inference_steps"]),
            "effective_num_inference_steps": int(int(sampling["num_inference_steps"]) * strength),
            "seed": seed,
            "seed_policy": "seed_plus_geometry_valid_manifest_index",
            "generation_batch_size": args.batch_size,
            "precision": str(config["precision"]),
            "scheduler": str(sampling["scheduler"]),
            "guidance_scale": float(sampling["guidance_scale"]),
            "prompt": str(model["prompt"]),
            "negative_prompt": str(model["negative_prompt"]),
            "control_guidance_start": 0.0,
            "control_guidance_end": float(sampling.get("control_guidance_end", 1.0)),
            "config_sha256": hashlib.sha256(
                project_path(args.config, root).read_bytes()
            ).hexdigest(),
            "eta": float(sampling["eta"]),
            "composition": composition,
            "controlnet_conditioning_scale": conditioning_scale,
            "image_format": "png",
            "lossless": True,
            "items": items,
        }
        write_json(run_root / "manifest.json", manifest)
        manifests.append(manifest)
        print(
            f"controlnet strength={strength:g}: generated {len(items)} images; "
            f"mean latency {manifest['mean_latency_ms']:.3f} ms"
        )
    return manifests


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate final PNGs with M2-Core-2")
    parser.add_argument("--config", default="configs/anonymizer/controlnet_v1.yaml")
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--input", default=None)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--geometry-root", default="data/processed/pins/geometry")
    parser.add_argument("--split", default="test")
    parser.add_argument("--missing-geometry", choices=("skip", "error"), default="skip")
    parser.add_argument("--output", default=None)
    parser.add_argument("--strengths", nargs="+", type=float, default=None)
    parser.add_argument("--conditioning-scale", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=8)
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--limit", type=int, default=None)
    subset.add_argument("--selection", help="Ordered JSON subset with full_index and input paths")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    generate(parse_args())


if __name__ == "__main__":
    main()
