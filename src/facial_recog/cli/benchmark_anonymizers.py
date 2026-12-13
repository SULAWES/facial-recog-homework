from __future__ import annotations

import argparse
import csv
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from facial_recog.core.config import load_runtime_config, project_path
from facial_recog.core.utils import write_json
from facial_recog.datasets.anonymizer import AnonymizationDataset
from facial_recog.datasets.transforms import save_png
from facial_recog.models.anonymizer.au import LibreFaceAUTeacher
from facial_recog.models.anonymizer.baselines import GaussianAnonymizer, MosaicAnonymizer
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


def _summary(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean_ms": float(array.mean()),
        "p50_ms": float(np.quantile(array, 0.50)),
        "p95_ms": float(np.quantile(array, 0.95)),
        "throughput_per_second": float(1000.0 / array.mean()),
    }


def _batch_indices(samples: int, batch_size: int, batches: int) -> list[list[int]]:
    return [
        [((batch * batch_size) + offset) % samples for offset in range(batch_size)]
        for batch in range(batches)
    ]


def _tensor_batch(items: list[dict[str, Tensor | str]], indices: list[int]) -> dict[str, Tensor]:
    keys = [key for key, value in items[indices[0]].items() if isinstance(value, Tensor)]
    return {
        key: torch.stack([items[index][key] for index in indices])  # type: ignore[list-item]
        for key in keys
    }


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _measure(
    function: Callable[[list[int], Path | None], None],
    indices: list[list[int]],
    *,
    batch_size: int,
    warmup_batches: int,
    output_root: Path | None = None,
) -> dict[str, float]:
    for batch in indices[:warmup_batches]:
        function(batch, None)
    values: list[float] = []
    for number, batch in enumerate(indices[warmup_batches:]):
        started = time.perf_counter()
        function(batch, output_root / f"batch_{number:03d}" if output_root else None)
        values.append((time.perf_counter() - started) * 1000.0 / batch_size)
    return _summary(values)


def _write_table(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row[field] for field in fields} for row in rows)


@torch.inference_mode()
def benchmark(args: argparse.Namespace) -> dict[str, Any]:
    root = Path(args.project_root or Path.cwd()).resolve()
    config = load_runtime_config(project_path(args.config, root), "latency_benchmark")
    settings = config["benchmark"]
    cgan_runtime = config["cgan"]
    cgan_config = load_runtime_config(project_path(cgan_runtime["config"], root), "cgan")
    data = config["data"]
    auxiliary = cgan_config["aux_identity"]
    composition = cgan_config["composition"]
    evaluation = evaluation_contract(cgan_config)
    au_conditioned = uses_au_condition(cgan_config)
    dataset = AnonymizationDataset(
        project_path(data["original_root"], root),
        project_path(data["manifest"], root),
        str(data["split"]),
        geometry_root=project_path(data["geometry_root"], root),
        canvas_size=tuple(int(value) for value in cgan_config["data"]["canvas_size"]),
        auxiliary_input_size=int(auxiliary["input_size"][0]),
        missing_geometry=str(data["missing_geometry"]),  # type: ignore[arg-type]
        augment=False,
        horizontal_flip_probability=0.0,
        mask_feather_radius=float(composition["mask_feather_radius"]),
        contour_dilation=int(composition["contour_dilation"]),
        limit=int(settings["samples"]),
        include_au_geometry=au_conditioned,
        include_au_regions=uses_spatial_au(cgan_config),
        include_expression_guidance="guidance" in cgan_config,
    )
    preloaded = [dataset[index] for index in range(len(dataset))]
    baseline_config = load_runtime_config(
        project_path(config["baselines"]["config"], root), "baseline"
    )
    feather_radius = float(baseline_config["mask"]["feather_radius"])
    compression = int(settings["png_compress_level"])
    warmup = int(settings["warmup_batches"])
    measured = int(settings["measured_batches"])
    pipeline_batches = int(settings["pipeline_batches"])
    rows: list[dict[str, Any]] = []

    methods = {} if getattr(args, "cgan_only", False) else baseline_config["methods"]
    for method, method_config in methods.items():
        anonymizer = (
            GaussianAnonymizer(feather_radius=feather_radius)
            if method == "gaussian"
            else MosaicAnonymizer(feather_radius=feather_radius)
        )
        for strength_value in method_config["strengths"]:
            strength = float(strength_value)
            for batch_size in (int(value) for value in settings["batch_sizes"]):
                compute_indices = _batch_indices(len(preloaded), batch_size, warmup + measured)

                def baseline_compute(
                    indices: list[int],
                    output: Path | None,
                    active_anonymizer: GaussianAnonymizer | MosaicAnonymizer = anonymizer,
                    active_strength: float = strength,
                ) -> None:
                    for offset, index in enumerate(indices):
                        item = preloaded[index]
                        image = item["image"].mul(255).round().byte().permute(1, 2, 0).numpy()
                        mask = item["mask"].squeeze(0).numpy()
                        result = active_anonymizer.anonymize(
                            image,
                            strength=active_strength,
                            face_mask=mask,
                        )
                        if output is not None:
                            save_png(result, output / f"{offset:03d}.png", compression)

                compute = _measure(
                    baseline_compute,
                    compute_indices,
                    batch_size=batch_size,
                    warmup_batches=warmup,
                )
                pipeline_indices = _batch_indices(len(dataset), batch_size, pipeline_batches)

                def baseline_pipeline(
                    indices: list[int],
                    output: Path | None,
                    active_anonymizer: GaussianAnonymizer | MosaicAnonymizer = anonymizer,
                    active_strength: float = strength,
                ) -> None:
                    if output is None:
                        return
                    for offset, index in enumerate(indices):
                        item = dataset[index]
                        image = item["image"].mul(255).round().byte().permute(1, 2, 0).numpy()
                        mask = item["mask"].squeeze(0).numpy()
                        result = active_anonymizer.anonymize(
                            image,
                            strength=active_strength,
                            face_mask=mask,
                        )
                        save_png(result, output / f"{offset:03d}.png", compression)

                with tempfile.TemporaryDirectory(prefix="fr_latency_") as temporary:
                    pipeline = _measure(
                        baseline_pipeline,
                        pipeline_indices,
                        batch_size=batch_size,
                        warmup_batches=0,
                        output_root=Path(temporary),
                    )
                rows.append(
                    {
                        "run": f"{method}_{strength:g}",
                        "method": method,
                        "strength": strength,
                        "batch_size": batch_size,
                        "device": "cpu",
                        **{f"compute_{key}": value for key, value in compute.items()},
                        **{f"pipeline_{key}": value for key, value in pipeline.items()},
                    }
                )

    device = torch.device(str(cgan_runtime["device"]))
    generator = build_cgan_generator(cgan_config).to(device)
    checkpoint = torch.load(
        project_path(cgan_runtime["checkpoint"], root), map_location=device, weights_only=False
    )
    contract = configured_contract(cgan_config)
    if checkpoint.get("conditioning_contract") != contract:
        raise ValueError("Benchmark conditioning/evaluation differs from checkpoint")
    if "guidance" in cgan_config:
        verify_guided_checkpoint(
            checkpoint, cgan_config["experiment"], cgan_config["losses"]["adversarial_weight"]
        )
    au_teacher = None
    if au_conditioned:
        au = cgan_config["aux_au"]
        au_teacher = (
            LibreFaceAUTeacher(project_path(au["checkpoint"], root), au["checkpoint_sha256"])
            .to(device)
            .eval()
        )
        if checkpoint.get("au_supervision") != {
            **au_teacher.metadata,
            "weight": float(cgan_config["losses"]["au_weight"]),
        }:
            raise ValueError("Benchmark AU teacher differs from training")
    generator.load_state_dict(checkpoint["generator"])
    generator.eval()
    guidance = build_guidance(cgan_config, root, device, training=False)
    encoder = (
        AuxiliaryFaceEncoder(
            pretrained=str(auxiliary["weights"]), input_size=int(auxiliary["input_size"][0])
        )
        .to(device)
        .eval()
    )
    calibration = torch.load(
        project_path(cgan_runtime["calibration_path"], root),
        map_location=device,
        weights_only=False,
    )
    prototypes = calibration["prototypes"].to(device)
    maximum_similarity = float(calibration["proxy_maximum_similarity"])
    alpha_value = float(cgan_runtime["alpha"])
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[str(cgan_config["precision"])]

    def cgan_forward(items: list[dict[str, Tensor | str]], indices: list[int]) -> Tensor:
        batch = _tensor_batch(items, indices)
        original = batch["image"].to(device)
        mask = batch["mask"].to(device)
        soft_mask = batch["soft_mask"].to(device)
        contour = batch["contour"].to(device)
        theta = batch["aux_theta"].to(device)
        render_inputs = {
            "image": original, "mask": mask, "soft_mask": soft_mask, "contour": contour,
        }
        if generator.spatial_au:
            render_inputs["au_regions"] = batch["au_regions"].to(device)
        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"
        ):
            if guidance is not None:
                render_inputs["face_box"] = batch["face_box"].to(device)
                render_inputs["organs"] = batch["organs"].to(device)
                guidance.prepare(render_inputs)
            original_embedding = encoder(original, theta)
            if evaluation is None:
                proxy = select_proxy_embeddings(
                    original_embedding, prototypes, maximum_similarity, random=False
                )
            else:
                proxy = select_path_proxy_embeddings(
                    original_embedding,
                    prototypes,
                    maximum_similarity,
                    [items[i]["path"] for i in indices],
                    evaluation["proxy_seed"],
                )
            au_target = (
                au_teacher(original, batch["au_quad"].to(device))
                if au_teacher is not None
                else None
            )
            alpha = original.new_full((len(indices),), alpha_value)
            condition = spherical_interpolate(original_embedding, proxy, alpha)
            final = render_cgan(
                generator,
                render_inputs,
                condition,
                align_color=bool(composition["align_color"]),
                au_condition=au_target,
                alpha=alpha,
            )
        _synchronize(device)
        return final

    for batch_size in (int(value) for value in settings["batch_sizes"]):
        compute_indices = _batch_indices(len(preloaded), batch_size, warmup + measured)

        def cgan_compute(indices: list[int], output: Path | None) -> None:
            _synchronize(device)
            final = cgan_forward(preloaded, indices)
            if output is not None:
                images = final.mul(255).round().byte().cpu().permute(0, 2, 3, 1).numpy()
                for offset, image in enumerate(images):
                    save_png(image, output / f"{offset:03d}.png", compression)

        compute = _measure(
            cgan_compute,
            compute_indices,
            batch_size=batch_size,
            warmup_batches=warmup,
        )
        pipeline_indices = _batch_indices(len(dataset), batch_size, pipeline_batches)

        def cgan_pipeline(indices: list[int], output: Path | None) -> None:
            if output is None:
                return
            loaded = [dataset[index] for index in indices]
            final = cgan_forward(loaded, list(range(len(loaded))))
            images = final.mul(255).round().byte().cpu().permute(0, 2, 3, 1).numpy()
            for offset, image in enumerate(images):
                save_png(image, output / f"{offset:03d}.png", compression)

        with tempfile.TemporaryDirectory(prefix="fr_latency_") as temporary:
            pipeline = _measure(
                cgan_pipeline,
                pipeline_indices,
                batch_size=batch_size,
                warmup_batches=0,
                output_root=Path(temporary),
            )
        rows.append(
            {
                "run": "cgan",
                "method": "cgan",
                "strength": alpha_value,
                "batch_size": batch_size,
                "device": str(device),
                **{f"compute_{key}": value for key, value in compute.items()},
                **{f"pipeline_{key}": value for key, value in pipeline.items()},
            }
        )

    output = config["output"]
    table_path = project_path(output["table"], root)
    _write_table(table_path, rows)
    report: dict[str, Any] = {
        "experiment": config["experiment"],
        "samples_preloaded": len(preloaded),
        "warmup_batches": warmup,
        "measured_batches": measured,
        "pipeline_batches": pipeline_batches,
        "pipeline_scope": "decode + geometry preprocessing + model + lossless PNG disk write",
        "rows": rows,
        "table": str(table_path),
    }
    write_json(project_path(output["report"], root), report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark anonymizer compute and pipeline latency"
    )
    parser.add_argument("--config", default="configs/eval/latency.yaml")
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--cgan-only", action="store_true", help="Skip Gaussian and mosaic runs")
    return parser.parse_args()


def main() -> None:
    report = benchmark(parse_args())
    print(f"latency benchmark: rows={len(report['rows'])}")


if __name__ == "__main__":
    main()
