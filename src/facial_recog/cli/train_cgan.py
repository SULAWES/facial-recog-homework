from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans
from torch.utils.data import DataLoader, Subset

from facial_recog.core.config import load_runtime_config, project_path
from facial_recog.core.utils import seed_everything
from facial_recog.datasets.anonymizer import AnonymizationDataset
from facial_recog.models.anonymizer.au import LibreFaceAUTeacher
from facial_recog.models.anonymizer.cgan import (
    AuxiliaryFaceEncoder,
    PatchDiscriminator,
    l2_normalize,
    parameters_in_millions,
)
from facial_recog.models.anonymizer.guidance import build_guidance
from facial_recog.models.anonymizer.protocol import (
    build_cgan_generator,
    evaluation_contract,
    uses_spatial_au,
)
from facial_recog.trainers.cgan import ConditionalGANTrainer
from facial_recog.trainers.cgan_diagnostics import EpochDiagnosticGate


@torch.inference_mode()
def _extract_auxiliary_features(
    encoder: AuxiliaryFaceEncoder,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> np.ndarray:
    features: list[np.ndarray] = []
    encoder.eval()
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        theta = batch["aux_theta"].to(device, non_blocking=True)
        with torch.amp.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=device.type == "cuda",
        ):
            features.append(encoder(images, theta).float().cpu().numpy())
    return np.concatenate(features)


def _calibrate_auxiliary(
    encoder: AuxiliaryFaceEncoder,
    loader: DataLoader,
    *,
    device: torch.device,
    amp_dtype: torch.dtype,
    negative_pairs: int,
    proxy_count: int,
    kmeans_batch_size: int,
    seed: int,
    output_path: Path,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    print("extracting auxiliary identity features for empirical calibration")
    features = _extract_auxiliary_features(encoder, loader, device, amp_dtype)
    if len(features) < 2:
        raise ValueError("Auxiliary calibration needs at least two samples")
    rng = np.random.default_rng(seed)
    left = rng.integers(0, len(features), size=negative_pairs)
    right = rng.integers(0, len(features), size=negative_pairs)
    collisions = left == right
    while bool(collisions.any()):
        right[collisions] = rng.integers(0, len(features), size=int(collisions.sum()))
        collisions = left == right
    negative_cosine = np.sum(features[left] * features[right], axis=1)
    actual_proxy_count = min(proxy_count, len(features))
    clustering = MiniBatchKMeans(
        n_clusters=actual_proxy_count,
        random_state=seed,
        batch_size=min(kmeans_batch_size, len(features)),
        n_init="auto",
    ).fit(features)
    prototypes = torch.from_numpy(clustering.cluster_centers_.astype(np.float32))
    prototypes = l2_normalize(prototypes).cpu()
    calibration: dict[str, Any] = {
        "schema_version": 1,
        "prototypes": prototypes,
        "proxy_maximum_similarity": float(np.quantile(negative_cosine, 0.50)),
        "push_margin": float(np.quantile(negative_cosine, 0.95)),
        "negative_pairs": negative_pairs,
        "feature_samples": len(features),
        "proxy_count": actual_proxy_count,
        "metadata": metadata,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(calibration, output_path)
    print(
        f"auxiliary calibration: samples={len(features)} proxies={actual_proxy_count} "
        f"q50={calibration['proxy_maximum_similarity']:.4f} "
        f"q95={calibration['push_margin']:.4f} path={output_path}"
    )
    return calibration


def _load_calibration(path: Path) -> dict[str, Any]:
    calibration = torch.load(path, map_location="cpu", weights_only=False)
    required = {
        "schema_version",
        "prototypes",
        "proxy_maximum_similarity",
        "push_margin",
    }
    missing = required - calibration.keys()
    if missing:
        raise ValueError(f"Invalid auxiliary calibration; missing {sorted(missing)}")
    if int(calibration["schema_version"]) != 1:
        raise ValueError("Unsupported auxiliary calibration schema")
    return calibration


def train(args: argparse.Namespace) -> None:
    root = Path(args.project_root or Path.cwd()).resolve()
    config = load_runtime_config(project_path(args.config, root), "cgan")
    seed = int(config["seed"])
    seed_everything(seed)
    device = torch.device(args.device)
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[str(config["precision"])]
    data_config = config["data"]
    auxiliary_config = config["aux_identity"]
    composition_config = config["composition"]
    augmentation_config = config["augmentation"]
    dataset_options = {
        "root": project_path(data_config["input_root"], root),
        "manifest": project_path(data_config["manifest"], root),
        "split": str(data_config["train_split"]),
        "geometry_root": project_path(data_config["geometry_root"], root),
        "canvas_size": tuple(int(value) for value in data_config["canvas_size"]),
        "auxiliary_input_size": int(auxiliary_config["input_size"][0]),
        "missing_geometry": str(data_config["missing_geometry"]),
        "mask_feather_radius": float(composition_config["mask_feather_radius"]),
        "contour_dilation": int(composition_config["contour_dilation"]),
        "limit": args.limit,
        "include_au_geometry": "aux_au" in config,
        "include_au_regions": uses_spatial_au(config),
        "include_expression_guidance": "guidance" in config,
    }
    train_source = AnonymizationDataset(
        augment=True,
        horizontal_flip_probability=float(augmentation_config["horizontal_flip_probability"]),
        **dataset_options,
    )
    evaluation_source = AnonymizationDataset(
        augment=False,
        horizontal_flip_probability=0.0,
        **dataset_options,
    )
    if train_source.records != evaluation_source.records:
        raise RuntimeError("Train and validation dataset record order changed")
    configured_validation_size = int(config["data"]["validation_size"])
    validation_size = (
        min(configured_validation_size, max(1, len(train_source) // 5))
        if args.limit is not None
        else configured_validation_size
    )
    if validation_size >= len(train_source):
        raise ValueError("validation_size must leave at least one training sample")
    permutation = torch.randperm(len(train_source), generator=torch.Generator().manual_seed(seed))
    validation_indices = permutation[:validation_size].tolist()
    train_indices = permutation[validation_size:].tolist()
    train_data = Subset(train_source, train_indices)
    validation_data = Subset(evaluation_source, validation_indices)
    calibration_data = Subset(evaluation_source, train_indices)
    training_config = config["training"]
    workers = args.workers if args.workers is not None else int(training_config["workers"])
    batch_size = args.batch_size or int(training_config["batch_size"])
    loader_options = {
        "num_workers": workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": workers > 0,
    }
    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        **loader_options,
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=int(training_config["validation_batch_size"]),
        shuffle=False,
        drop_last=False,
        **loader_options,
    )
    print(
        f"cgan samples: train={len(train_data)} validation={len(validation_data)} "
        f"missing_geometry={train_source.missing_geometry_count}"
    )
    auxiliary_encoder = AuxiliaryFaceEncoder(
        pretrained=str(auxiliary_config["weights"]),
        input_size=int(auxiliary_config["input_size"][0]),
    ).to(device)
    checkpoint_dir = project_path(args.checkpoint_dir or config["output"]["checkpoint_dir"], root)
    calibration_path = project_path(
        args.calibration_path or auxiliary_config["calibration_path"], root
    )
    if args.limit is not None and args.calibration_path is None:
        calibration_path = checkpoint_dir / "auxiliary_calibration.pt"
    if args.recalibrate or not calibration_path.is_file():
        calibration_loader = DataLoader(
            calibration_data,
            batch_size=int(training_config["validation_batch_size"]),
            shuffle=False,
            drop_last=False,
            **loader_options,
        )
        calibration = _calibrate_auxiliary(
            auxiliary_encoder,
            calibration_loader,
            device=device,
            amp_dtype=amp_dtype,
            negative_pairs=int(auxiliary_config["negative_pairs"]),
            proxy_count=int(auxiliary_config["proxy_count"]),
            kmeans_batch_size=int(auxiliary_config["kmeans_batch_size"]),
            seed=seed,
            output_path=calibration_path,
            metadata={
                "architecture": auxiliary_config["architecture"],
                "weights": auxiliary_config["weights"],
                "train_samples": len(calibration_data),
            },
        )
        del calibration_loader
    else:
        calibration = _load_calibration(calibration_path)
        print(
            f"loaded auxiliary calibration: proxies={len(calibration['prototypes'])} "
            f"q50={float(calibration['proxy_maximum_similarity']):.4f} "
            f"q95={float(calibration['push_margin']):.4f}"
        )
    model_config = config["model"]
    generator = build_cgan_generator(config)
    discriminator = PatchDiscriminator(
        base_channels=int(model_config["discriminator_base_channels"]),
        layers=int(model_config["discriminator_layers"]),
    )
    print(
        f"model parameters: generator={parameters_in_millions((generator,)):.2f}M "
        f"discriminator={parameters_in_millions((discriminator,)):.2f}M"
    )
    optimizer_config = config["optimizers"]

    def build_optimizer(module: torch.nn.Module, settings: dict[str, Any]) -> torch.optim.Adam:
        return torch.optim.Adam(
            module.parameters(),
            lr=float(settings["lr"]),
            betas=tuple(float(value) for value in settings["betas"]),
            weight_decay=float(settings["weight_decay"]),
        )

    generator_optimizer = build_optimizer(generator, optimizer_config["generator"])
    discriminator_optimizer = build_optimizer(discriminator, optimizer_config["discriminator"])
    epochs = args.epochs or int(training_config["epochs"])
    generator_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        generator_optimizer, T_max=epochs
    )
    discriminator_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        discriminator_optimizer, T_max=epochs
    )
    alpha_config = config["alpha"]
    losses = config["losses"]
    ada = config["ada"]
    au_teacher = None
    if "aux_au" in config:
        au_config = config["aux_au"]
        au_teacher = LibreFaceAUTeacher(
            project_path(au_config["checkpoint"], root),
            str(au_config["checkpoint_sha256"]),
        )
        print(f"AU supervision: {au_teacher.metadata} weight={losses['au_weight']}")
    trainer = ConditionalGANTrainer(
        generator,
        discriminator,
        auxiliary_encoder,
        calibration["prototypes"],
        proxy_maximum_similarity=float(calibration["proxy_maximum_similarity"]),
        push_margin=float(calibration["push_margin"]),
        generator_optimizer=generator_optimizer,
        discriminator_optimizer=discriminator_optimizer,
        generator_scheduler=generator_scheduler,
        discriminator_scheduler=discriminator_scheduler,
        device=device,
        checkpoint_dir=checkpoint_dir,
        amp_dtype=amp_dtype,
        alpha_zero_probability=float(alpha_config["zero_probability"]),
        alpha_one_probability=float(alpha_config["one_probability"]),
        adversarial_weight=float(losses["adversarial_weight"]),
        identity_weight=float(losses["identity_weight"]),
        expression_weight=float(losses["expression_weight"]),
        reconstruction_weight=float(losses["reconstruction_weight"]),
        push_weight=float(losses["push_weight"]),
        align_color=bool(composition_config["align_color"]),
        gradient_clip_norm=float(training_config["gradient_clip_norm"]),
        ada_initial_probability=float(ada["initial_probability"]),
        ada_maximum_probability=float(ada["maximum_probability"]),
        ada_target=float(ada["target"]),
        ada_interval=int(ada["interval"]),
        ada_speed_kimg=float(ada["speed_kimg"]),
        ada_brightness=float(ada["brightness"]),
        ada_contrast=float(ada["contrast"]),
        au_teacher=au_teacher,
        guidance=build_guidance(config, root, device, training=True),
        au_weight=float(losses.get("au_weight", 0.0)),
        expression_scope=str(losses.get("expression_scope", "all")),
        expression_decay=losses.get("expression_decay"),
        evaluation=evaluation_contract(config),
        push_mode=losses.get("push_mode", "endpoint"),
        selection_metric=training_config.get("selection_metric", "total"),
        diagnostic_gate=(
            EpochDiagnosticGate.from_config(root, config)
            if "diagnostic_gate" in training_config else None
        ),
    )
    if trainer.conditioning is not None:
        print(f"Conditioning/evaluation: {trainer.conditioning}")
    if args.resume:
        trainer.resume(project_path(args.resume, root), experiment=config["experiment"])
    trainer.fit(
        train_loader,
        validation_loader,
        epochs,
        metadata={
            "experiment": config["experiment"],
            "config": str(args.config),
            "ada_statistic": str(ada["statistic"]),
            "ada_target": float(ada["target"]),
            "calibration_path": str(calibration_path),
            "train_samples": len(train_data),
            "validation_samples": len(validation_data),
            "au_supervision": trainer.au_supervision,
            "conditioning_contract": trainer.conditioning,
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the M2-Core-1 continuous-alpha cGAN")
    parser.add_argument("--config", default="configs/anonymizer/cgan_alpha_v3_ada_statfix.yaml")
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--calibration-path", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--recalibrate", action="store_true")
    parser.add_argument("--resume", default=None)
    return parser.parse_args()


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()
