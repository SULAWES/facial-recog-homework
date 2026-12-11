from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Subset

from facial_recog.core.config import load_runtime_config, project_path
from facial_recog.core.utils import seed_everything
from facial_recog.datasets.anonymizer import AnonymizationDataset
from facial_recog.models.anonymizer.controlnet import diffusion_dtype
from facial_recog.trainers.controlnet import ControlNetTrainer


def _prompt_embedding(
    tokenizer: Any,
    text_encoder: torch.nn.Module,
    prompt: str,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    tokens = tokenizer(
        [prompt],
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    with torch.inference_mode():
        return text_encoder(tokens.input_ids.to(device), return_dict=False)[0].to(dtype=dtype)


def _cosine_with_warmup(step: int, *, warmup_steps: int, total_steps: int) -> float:
    if warmup_steps and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))


def train(args: argparse.Namespace) -> None:
    try:
        from diffusers import AutoencoderKL, ControlNetModel, DDPMScheduler, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "M2-Core-2 requires the optional diffusion dependencies; install .[diffusion]"
        ) from exc

    root = Path(args.project_root or Path.cwd()).resolve()
    config = load_runtime_config(project_path(args.config, root), "controlnet")
    seed = int(config["seed"])
    seed_everything(seed, deterministic=False)
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device(args.device)
    amp_dtype = diffusion_dtype(str(config["precision"]))
    data = config["data"]
    composition = config["composition"]
    dataset_options = {
        "root": project_path(data["input_root"], root),
        "manifest": project_path(data["manifest"], root),
        "split": str(data["train_split"]),
        "geometry_root": project_path(data["geometry_root"], root),
        "canvas_size": tuple(int(value) for value in data["canvas_size"]),
        "missing_geometry": str(data["missing_geometry"]),
        "mask_feather_radius": float(composition["mask_feather_radius"]),
        "contour_dilation": int(composition["contour_dilation"]),
        "organ_condition_size": (
            tuple(data["diffusion_size"]) if data.get("condition_mode") == "organs" else None
        ),
        "limit": args.limit,
    }
    train_source = AnonymizationDataset(
        augment=True,
        horizontal_flip_probability=0.5,
        **dataset_options,
    )
    evaluation_source = AnonymizationDataset(
        augment=False,
        horizontal_flip_probability=0.0,
        **dataset_options,
    )
    if train_source.records != evaluation_source.records:
        raise RuntimeError("ControlNet train and validation record order changed")
    validation_size = int(data["validation_size"])
    if args.limit is not None:
        validation_size = min(validation_size, max(1, len(train_source) // 5))
    if validation_size >= len(train_source):
        raise ValueError("validation_size must leave at least one ControlNet training sample")
    permutation = torch.randperm(len(train_source), generator=torch.Generator().manual_seed(seed))
    validation_indices = permutation[:validation_size].tolist()
    train_indices = permutation[validation_size:].tolist()
    train_data = Subset(train_source, train_indices)
    validation_data = Subset(evaluation_source, validation_indices)
    training = config["training"]
    workers = args.workers if args.workers is not None else int(training["workers"])
    batch_size = args.batch_size or int(training["batch_size"])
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
        generator=torch.Generator().manual_seed(seed),
        **loader_options,
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=int(training["validation_batch_size"]),
        shuffle=False,
        drop_last=False,
        **loader_options,
    )
    print(
        f"controlnet samples: train={len(train_data)} validation={len(validation_data)} "
        f"missing_geometry={train_source.missing_geometry_count}"
    )

    model = config["model"]
    pretrained_path = project_path(model["pretrained_model_path"], root)
    if not pretrained_path.is_dir():
        raise FileNotFoundError(f"Stable Diffusion model is missing: {pretrained_path}")
    noise_scheduler = DDPMScheduler.from_pretrained(
        str(pretrained_path), subfolder="scheduler", local_files_only=True
    )
    tokenizer = CLIPTokenizer.from_pretrained(
        str(pretrained_path), subfolder="tokenizer", local_files_only=True
    )
    text_encoder = CLIPTextModel.from_pretrained(
        str(pretrained_path),
        subfolder="text_encoder",
        dtype=amp_dtype,
        local_files_only=True,
    ).to(device)
    vae = AutoencoderKL.from_pretrained(
        str(pretrained_path),
        subfolder="vae",
        torch_dtype=amp_dtype,
        local_files_only=True,
    ).to(device)
    unet = UNet2DConditionModel.from_pretrained(
        str(pretrained_path),
        subfolder="unet",
        local_files_only=True,
    )
    for frozen in (text_encoder, vae, unet):
        frozen.requires_grad_(False)
        frozen.eval()
    conditional_embedding = _prompt_embedding(
        tokenizer,
        text_encoder,
        str(model["prompt"]),
        device=device,
        dtype=amp_dtype,
    )
    unconditional_embedding = _prompt_embedding(
        tokenizer,
        text_encoder,
        str(model["negative_prompt"]),
        device=device,
        dtype=amp_dtype,
    )
    del text_encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()

    checkpoint_dir = project_path(
        args.checkpoint_dir or config["output"]["checkpoint_dir"], root
    )
    resume_path = project_path(args.resume, root) if args.resume else None
    warm_start = (
        project_path(model["init_controlnet"], root) if "init_controlnet" in model else None
    )
    if resume_path and warm_start and resume_path.resolve() != (checkpoint_dir / "last").resolve():
        raise ValueError("Fine-tuning can resume only from this experiment's last checkpoint")
    weights = resume_path / "controlnet" if resume_path else warm_start
    if not resume_path and checkpoint_dir.exists() and any(checkpoint_dir.iterdir()):
        raise FileExistsError(f"Fresh training requires an empty directory: {checkpoint_dir}")
    if weights is not None:
        controlnet = ControlNetModel.from_pretrained(str(weights), local_files_only=True)
    else:
        controlnet = ControlNetModel.from_unet(
            unet,
            conditioning_channels=int(model["conditioning_channels"]),
        )
    unet.to(device=device, dtype=amp_dtype)
    controlnet.to(device=device, dtype=torch.float32)
    if bool(training["gradient_checkpointing"]):
        controlnet.enable_gradient_checkpointing()
    optimizer_config = config["optimizer"]
    optimizer = torch.optim.AdamW(
        controlnet.parameters(),
        lr=float(optimizer_config["lr"]),
        betas=tuple(float(value) for value in optimizer_config["betas"]),
        weight_decay=float(optimizer_config["weight_decay"]),
    )
    epochs = args.epochs or int(training["epochs"])
    accumulation = int(training["gradient_accumulation_steps"])
    updates_per_epoch = len(train_loader) // accumulation
    if not updates_per_epoch:
        raise ValueError("Training split is smaller than one effective batch")
    total_steps = updates_per_epoch * epochs
    warmup_steps = int(optimizer_config["warmup_steps"])
    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: _cosine_with_warmup(
            step,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
        ),
    )
    trainer = ControlNetTrainer(
        controlnet,
        unet,
        vae,
        noise_scheduler,
        conditional_embedding=conditional_embedding,
        unconditional_embedding=unconditional_embedding,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        device=device,
        amp_dtype=amp_dtype,
        diffusion_size=tuple(int(value) for value in data["diffusion_size"]),
        gradient_accumulation_steps=accumulation,
        gradient_clip_norm=float(training["gradient_clip_norm"]),
        caption_dropout_probability=float(training["caption_dropout_probability"]),
        inner_face_loss_weight=float(training["inner_face_loss_weight"]),
        validation_batches=int(training["validation_batches"]),
        checkpoint_dir=checkpoint_dir,
        seed=seed,
    )
    if resume_path is not None:
        trainer.resume(resume_path)
    trainable_parameters = sum(parameter.numel() for parameter in controlnet.parameters())
    print(
        f"controlnet trainable parameters={trainable_parameters / 1e6:.2f}M "
        f"physical_batch={batch_size} effective_batch={batch_size * accumulation} "
        f"updates={total_steps}"
    )
    trainer.fit(
        train_loader,
        validation_loader,
        epochs,
        metadata={
            "experiment": config["experiment"],
            "config": str(args.config),
            "pretrained_model_path": str(pretrained_path),
            "train_samples": len(train_data),
            "validation_samples": len(validation_data),
            "diffusion_size": list(data["diffusion_size"]),
            "initial_controlnet_weights": str(warm_start) if warm_start else None,
            "condition_mode": data.get("condition_mode", "contour"),
            "training_canvas_size": list(data["canvas_size"]),
            "effective_batch_size": batch_size * accumulation,
            "physical_batch_size": batch_size,
            "gradient_accumulation_steps": accumulation,
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the M2-Core-2 ControlNet branch")
    parser.add_argument("--config", default="configs/anonymizer/controlnet_v1.yaml")
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", default=None)
    return parser.parse_args()


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()
