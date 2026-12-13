from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from facial_recog.core.config import load_runtime_config, project_path
from facial_recog.core.utils import seed_everything, write_json
from facial_recog.datasets.anonymizer import AnonymizationDataset
from facial_recog.datasets.transforms import save_png
from facial_recog.models.anonymizer.au import LibreFaceAUTeacher
from facial_recog.models.anonymizer.cgan import (
    AuxiliaryFaceEncoder,
    select_path_proxy_embeddings,
    select_proxy_embeddings,
    spherical_interpolate,
)
from facial_recog.models.anonymizer.guidance import build_guidance
from facial_recog.models.anonymizer.protocol import (
    build_cgan_generator,
    configured_contract,
    evaluation_contract,
    render_cgan,
    uses_au_condition,
    uses_spatial_au,
    verify_guided_checkpoint,
)


def _alpha_name(alpha: float) -> str:
    return f"cgan_alpha{alpha:g}".replace(".", "p")


def _load_calibration(path: Path) -> dict[str, Any]:
    calibration = torch.load(path, map_location="cpu", weights_only=False)
    if int(calibration.get("schema_version", -1)) != 1:
        raise ValueError(f"Unsupported auxiliary calibration: {path}")
    return calibration


@torch.inference_mode()
def generate(args: argparse.Namespace) -> list[dict[str, Any]]:
    root = Path(args.project_root or Path.cwd()).resolve()
    config = load_runtime_config(project_path(args.config, root), "cgan")
    seed = int(config["seed"])
    seed_everything(seed)
    data_config = load_runtime_config(root / "configs/data.yaml", "data")["pins"]
    cgan_data = config["data"]
    auxiliary_config = config["aux_identity"]
    composition = config["composition"]
    output_config = config["output"]
    device = torch.device(args.device)
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[str(config["precision"])]
    evaluation = evaluation_contract(config)
    au_conditioned = uses_au_condition(config)
    dataset = AnonymizationDataset(
        project_path(args.input or data_config["root"], root),
        project_path(args.manifest or data_config["manifest"], root),
        args.split,
        geometry_root=project_path(args.geometry_root, root),
        canvas_size=tuple(int(value) for value in cgan_data["canvas_size"]),
        auxiliary_input_size=int(auxiliary_config["input_size"][0]),
        missing_geometry=args.missing_geometry,
        augment=False,
        horizontal_flip_probability=0.0,
        mask_feather_radius=float(composition["mask_feather_radius"]),
        contour_dilation=int(composition["contour_dilation"]),
        limit=args.limit,
        include_au_geometry=au_conditioned,
        include_au_regions=uses_spatial_au(config),
        include_expression_guidance="guidance" in config,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    generator = build_cgan_generator(config).to(device)
    checkpoint_path = project_path(
        args.checkpoint or Path(output_config["checkpoint_dir"]) / "best.pt",
        root,
    )
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    contract = configured_contract(config)
    if checkpoint.get("conditioning_contract") != contract:
        raise ValueError("Generator conditioning/evaluation contract differs from checkpoint")
    if "guidance" in config:
        verify_guided_checkpoint(
            checkpoint, config["experiment"], config["losses"]["adversarial_weight"]
        )
    au_teacher = None
    if au_conditioned:
        au_config = config["aux_au"]
        au_teacher = (
            LibreFaceAUTeacher(
                project_path(au_config["checkpoint"], root), au_config["checkpoint_sha256"]
            )
            .to(device)
            .eval()
        )
        if checkpoint.get("au_supervision") != {
            **au_teacher.metadata,
            "weight": float(config["losses"]["au_weight"]),
        }:
            raise ValueError("Inference AU teacher differs from the training teacher")
    generator.load_state_dict(checkpoint["generator"])
    generator.eval()
    guidance = build_guidance(config, root, device, training=False)
    auxiliary_encoder = (
        AuxiliaryFaceEncoder(
            pretrained=str(auxiliary_config["weights"]),
            input_size=int(auxiliary_config["input_size"][0]),
        )
        .to(device)
        .eval()
    )
    calibration_path = project_path(
        args.calibration_path or auxiliary_config["calibration_path"], root
    )
    calibration = _load_calibration(calibration_path)
    prototypes = calibration["prototypes"].to(device)
    maximum_similarity = float(calibration["proxy_maximum_similarity"])
    alphas = args.alphas or [float(value) for value in output_config["alphas"]]
    if any(alpha < 0 or alpha > 1 for alpha in alphas):
        raise ValueError("All inference alpha values must be within [0, 1]")
    output_root = project_path(args.output or output_config["inference_root"], root)
    manifests: list[dict[str, Any]] = []
    for alpha_value in alphas:
        run_root = output_root / _alpha_name(alpha_value)
        if run_root.exists() and any(run_root.iterdir()) and not args.overwrite:
            raise FileExistsError(f"Output run is not empty: {run_root}")
        items: list[dict[str, Any]] = []
        proxy_generator = torch.Generator(device=device.type).manual_seed(seed)
        for batch in loader:
            original = batch["image"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            soft_mask = batch["soft_mask"].to(device, non_blocking=True)
            contour = batch["contour"].to(device, non_blocking=True)
            theta = batch["aux_theta"].to(device, non_blocking=True)
            render_inputs = {
                "image": original, "mask": mask, "soft_mask": soft_mask, "contour": contour,
            }
            if generator.spatial_au:
                render_inputs["au_regions"] = batch["au_regions"].to(device, non_blocking=True)
            paths = list(batch["path"])
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=device.type == "cuda",
            ):
                if guidance is not None:
                    render_inputs["face_box"] = batch["face_box"].to(device)
                    render_inputs["organs"] = batch["organs"].to(device)
                    guidance.prepare(render_inputs)
                original_embedding = auxiliary_encoder(original, theta)
                if evaluation is None:
                    proxy = select_proxy_embeddings(
                        original_embedding,
                        prototypes,
                        maximum_similarity,
                        random=True,
                        generator=proxy_generator,
                    )
                else:
                    proxy = select_path_proxy_embeddings(
                        original_embedding,
                        prototypes,
                        maximum_similarity,
                        paths,
                        evaluation["proxy_seed"],
                    )
                au_target = (
                    au_teacher(original, batch["au_quad"].to(device))
                    if au_teacher is not None
                    else None
                )
                alpha = original.new_full((len(original),), alpha_value)
                condition = spherical_interpolate(original_embedding, proxy, alpha)
                final = render_cgan(
                    generator,
                    render_inputs,
                    condition,
                    align_color=bool(composition["align_color"]),
                    au_condition=au_target,
                    alpha=alpha,
                )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            latency_ms = (time.perf_counter() - started) * 1000.0 / len(original)
            final_uint8 = (
                final.clamp(0.0, 1.0).mul(255).round().byte().cpu().permute(0, 2, 3, 1).numpy()
            )
            for path_value, image in zip(paths, final_uint8, strict=True):
                relative = Path(path_value).with_suffix(".png")
                save_png(
                    image,
                    run_root / relative,
                    compress_level=int(output_config["png_compress_level"]),
                )
                items.append(
                    {
                        "input": path_value,
                        "output": relative.as_posix(),
                        "status": "ok",
                        "latency_ms": latency_ms,
                        "mask_source": "cached_inner_face_mask",
                    }
                )
        latencies = [float(item["latency_ms"]) for item in items]
        manifest: dict[str, Any] = {
            "schema_version": 2,
            "method": "cgan",
            "strength": alpha_value,
            "alpha": alpha_value,
            "checkpoint": str(checkpoint_path),
            "checkpoint_epoch": int(checkpoint["epoch"]),
            "conditioning_contract": contract,
            "au_condition_teacher": None if au_teacher is None else au_teacher.metadata,
            "auxiliary_calibration": str(calibration_path),
            "input_manifest": str(project_path(args.manifest or data_config["manifest"], root)),
            "split": args.split,
            "coordinate_space": "geometry_canvas",
            "canvas_size": [int(value) for value in cgan_data["canvas_size"]],
            "selected_count": len(dataset),
            "count": len(items),
            "skipped_missing_geometry": dataset.missing_geometry_count,
            "mean_latency_ms": sum(latencies) / len(latencies),
            "image_format": "png",
            "lossless": True,
            "items": items,
        }
        write_json(run_root / "manifest.json", manifest)
        manifests.append(manifest)
        print(
            f"cgan alpha={alpha_value:g}: generated {len(items)} images; "
            f"mean latency {manifest['mean_latency_ms']:.3f} ms"
        )
    return manifests


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate final PNGs with M2-Core-1")
    parser.add_argument("--config", default="configs/anonymizer/cgan_alpha_v3_ada_statfix.yaml")
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--calibration-path", default=None)
    parser.add_argument("--input", default=None)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--geometry-root", default="data/processed/pins/geometry")
    parser.add_argument("--split", default="test")
    parser.add_argument("--missing-geometry", choices=("skip", "error"), default="skip")
    parser.add_argument("--output", default=None)
    parser.add_argument("--alphas", nargs="+", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    generate(parse_args())


if __name__ == "__main__":
    main()
