from __future__ import annotations

import math
from collections.abc import Mapping
from itertools import islice
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.utils.data import DataLoader

from facial_recog.core.utils import write_json
from facial_recog.models.anonymizer.controlnet import (
    encode_vae_latents,
    prepare_control_image,
    prepare_latent_mask,
    resize_image_tensor,
    weighted_noise_mse,
)


class ControlNetTrainer:
    """Single-GPU trainer for a frozen SD backbone and trainable ControlNet branch."""

    def __init__(
        self,
        controlnet: torch.nn.Module,
        unet: torch.nn.Module,
        vae: torch.nn.Module,
        noise_scheduler: Any,
        *,
        conditional_embedding: Tensor,
        unconditional_embedding: Tensor,
        optimizer: torch.optim.Optimizer,
        lr_scheduler: torch.optim.lr_scheduler.LRScheduler,
        device: torch.device,
        amp_dtype: torch.dtype,
        diffusion_size: tuple[int, int],
        gradient_accumulation_steps: int,
        gradient_clip_norm: float,
        caption_dropout_probability: float,
        inner_face_loss_weight: float,
        validation_batches: int,
        checkpoint_dir: Path,
        seed: int,
    ) -> None:
        self.controlnet = controlnet
        self.unet = unet
        self.vae = vae
        self.noise_scheduler = noise_scheduler
        self.conditional_embedding = conditional_embedding
        self.unconditional_embedding = unconditional_embedding
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.device = device
        self.amp_dtype = amp_dtype
        self.diffusion_size = diffusion_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.gradient_clip_norm = gradient_clip_norm
        self.caption_dropout_probability = caption_dropout_probability
        self.inner_face_loss_weight = inner_face_loss_weight
        self.validation_batches = validation_batches
        self.checkpoint_dir = checkpoint_dir
        self.seed = seed
        self.global_step = 0
        self.best_validation_loss = math.inf
        self.start_epoch = 0
        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=device.type == "cuda" and amp_dtype == torch.float16,
        )

    def _prompt_embeddings(self, batch_size: int, *, training: bool) -> Tensor:
        conditional = self.conditional_embedding.expand(batch_size, -1, -1)
        if not training or self.caption_dropout_probability == 0:
            return conditional
        drop = torch.rand(batch_size, device=self.device) < self.caption_dropout_probability
        unconditional = self.unconditional_embedding.expand(batch_size, -1, -1)
        return torch.where(drop[:, None, None], unconditional, conditional)

    def _loss(
        self,
        batch: Mapping[str, Tensor | list[str]],
        *,
        training: bool,
        validation_index: int = 0,
    ) -> Tensor:
        original = batch["image"]
        contour = batch["contour"]
        soft_mask = batch["soft_mask"]
        assert isinstance(original, Tensor)
        assert isinstance(contour, Tensor)
        assert isinstance(soft_mask, Tensor)
        original = original.to(self.device, non_blocking=True)
        contour = contour.to(self.device, non_blocking=True)
        soft_mask = soft_mask.to(self.device, non_blocking=True)
        images = resize_image_tensor(original, self.diffusion_size, mode="bicubic")
        images = images.clamp(0, 1).mul(2.0).sub(1.0).to(dtype=self.amp_dtype)
        control = prepare_control_image(contour, self.diffusion_size).to(dtype=self.amp_dtype)
        generator = None
        if not training:
            generator = torch.Generator(device=self.device.type).manual_seed(
                self.seed + 100_000 + validation_index
            )
        with torch.no_grad(), torch.amp.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
            enabled=self.device.type == "cuda",
        ):
            latents = encode_vae_latents(self.vae, images, deterministic=not training)
        noise = torch.randn(
            latents.shape,
            generator=generator,
            device=self.device,
            dtype=latents.dtype,
        )
        timesteps = torch.randint(
            0,
            int(self.noise_scheduler.config.num_train_timesteps),
            (len(latents),),
            generator=generator,
            device=self.device,
            dtype=torch.long,
        )
        noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)
        prompt_embeddings = self._prompt_embeddings(len(latents), training=training)
        latent_mask = prepare_latent_mask(
            soft_mask,
            (noisy_latents.shape[-1], noisy_latents.shape[-2]),
        )
        with torch.amp.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
            enabled=self.device.type == "cuda",
        ):
            down_residuals, mid_residual = self.controlnet(
                noisy_latents,
                timesteps,
                encoder_hidden_states=prompt_embeddings,
                controlnet_cond=control,
                return_dict=False,
            )
            prediction = self.unet(
                noisy_latents,
                timesteps,
                encoder_hidden_states=prompt_embeddings,
                down_block_additional_residuals=down_residuals,
                mid_block_additional_residual=mid_residual,
                return_dict=False,
            )[0]
            prediction_type = str(self.noise_scheduler.config.prediction_type)
            if prediction_type == "epsilon":
                target = noise
            elif prediction_type == "v_prediction":
                target = self.noise_scheduler.get_velocity(latents, noise, timesteps)
            else:
                raise ValueError(f"Unsupported scheduler prediction type: {prediction_type}")
            return weighted_noise_mse(
                prediction,
                target,
                latent_mask,
                self.inner_face_loss_weight,
            )

    def train_epoch(self, loader: DataLoader, epoch: int) -> float:
        self.controlnet.train()
        self.unet.eval()
        self.vae.eval()
        self.optimizer.zero_grad(set_to_none=True)
        total = 0.0
        samples = 0
        batches = len(loader) // self.gradient_accumulation_steps * self.gradient_accumulation_steps
        for index, batch in enumerate(islice(loader, batches)):
            loss = self._loss(batch, training=True)
            scaled_loss = loss / self.gradient_accumulation_steps
            self.scaler.scale(scaled_loss).backward()
            should_step = (index + 1) % self.gradient_accumulation_steps == 0
            if should_step:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.controlnet.parameters(), self.gradient_clip_norm
                )
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                self.lr_scheduler.step()
                self.global_step += 1
            batch_size = len(batch["image"])
            total += float(loss.detach()) * batch_size
            samples += batch_size
            if (index + 1) % 100 == 0 or index + 1 == batches:
                print(
                    f"controlnet epoch={epoch + 1} batch={index + 1}/{batches} "
                    f"loss={total / samples:.6f} lr={self.optimizer.param_groups[0]['lr']:.3e}"
                )
        return total / samples

    @torch.inference_mode()
    def validate(self, loader: DataLoader) -> float:
        self.controlnet.eval()
        self.unet.eval()
        self.vae.eval()
        total = 0.0
        samples = 0
        for index, batch in enumerate(loader):
            if self.validation_batches and index >= self.validation_batches:
                break
            loss = self._loss(batch, training=False, validation_index=index)
            batch_size = len(batch["image"])
            total += float(loss) * batch_size
            samples += batch_size
        if not samples:
            raise RuntimeError("ControlNet validation loader produced no samples")
        return total / samples

    def _save_weights(self, name: str, metadata: dict[str, Any]) -> None:
        target = self.checkpoint_dir / name
        target.mkdir(parents=True, exist_ok=True)
        self.controlnet.save_pretrained(target / "controlnet", safe_serialization=True)
        write_json(target / "metadata.json", metadata)

    def _save_last(self, epoch: int, metadata: dict[str, Any]) -> None:
        self._save_weights("last", metadata)
        torch.save(
            {
                "schema_version": 1,
                "epoch": epoch,
                "global_step": self.global_step,
                "best_validation_loss": self.best_validation_loss,
                "optimizer": self.optimizer.state_dict(),
                "lr_scheduler": self.lr_scheduler.state_dict(),
                "scaler": self.scaler.state_dict(),
            },
            self.checkpoint_dir / "last" / "training_state.pt",
        )

    def resume(self, checkpoint: Path) -> None:
        state = torch.load(checkpoint / "training_state.pt", map_location=self.device)
        if int(state.get("schema_version", -1)) != 1:
            raise ValueError(f"Unsupported ControlNet training state: {checkpoint}")
        self.optimizer.load_state_dict(state["optimizer"])
        self.lr_scheduler.load_state_dict(state["lr_scheduler"])
        self.scaler.load_state_dict(state["scaler"])
        self.start_epoch = int(state["epoch"]) + 1
        self.global_step = int(state["global_step"])
        self.best_validation_loss = float(state["best_validation_loss"])

    def fit(
        self,
        train_loader: DataLoader,
        validation_loader: DataLoader,
        epochs: int,
        *,
        metadata: dict[str, Any],
    ) -> None:
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        for epoch in range(self.start_epoch, epochs):
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)
            train_loss = self.train_epoch(train_loader, epoch)
            validation_loss = self.validate(validation_loader)
            peak_memory_gib = (
                torch.cuda.max_memory_reserved(self.device) / 1024**3
                if self.device.type == "cuda"
                else 0.0
            )
            improved = validation_loss < self.best_validation_loss
            if improved:
                self.best_validation_loss = validation_loss
            epoch_metadata = {
                **metadata,
                "epoch": epoch,
                "global_step": self.global_step,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "best_validation_loss": self.best_validation_loss,
                "peak_cuda_memory_gib": peak_memory_gib,
            }
            self._save_last(epoch, epoch_metadata)
            if improved:
                self._save_weights("best", epoch_metadata)
            print(
                f"controlnet epoch={epoch + 1}/{epochs} train={train_loss:.6f} "
                f"validation={validation_loss:.6f} best={self.best_validation_loss:.6f} "
                f"peak_cuda_memory={peak_memory_gib:.2f} GiB"
            )
