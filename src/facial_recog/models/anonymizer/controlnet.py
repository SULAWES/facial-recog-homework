from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor


def resize_image_tensor(
    image: Tensor,
    size: tuple[int, int],
    *,
    mode: str = "bicubic",
) -> Tensor:
    """Resize BCHW tensors while enabling antialiasing for continuous images."""
    if image.ndim != 4:
        raise ValueError("image must have shape [B, C, H, W]")
    height, width = size[1], size[0]
    if image.shape[-2:] == (height, width):
        return image
    options: dict[str, Any] = {"size": (height, width), "mode": mode}
    if mode in {"bilinear", "bicubic"}:
        options.update({"align_corners": False, "antialias": True})
    return F.interpolate(image, **options)


def prepare_control_image(contour: Tensor, size: tuple[int, int]) -> Tensor:
    """Pass through native organ maps or replicate the legacy binary contour."""
    if contour.ndim == 4 and contour.shape[1] == 3:
        if contour.shape[-2:] != (size[1], size[0]):
            raise ValueError("Organ conditions must be rendered at diffusion resolution")
        return contour
    if contour.ndim != 4 or contour.shape[1] != 1:
        raise ValueError("contour must have shape [B, 1, H, W]")
    resized = resize_image_tensor(contour, size, mode="nearest")
    return resized.expand(-1, 3, -1, -1).contiguous()


def prepare_latent_mask(mask: Tensor, latent_size: tuple[int, int]) -> Tensor:
    """Resize a soft image-space mask to latent resolution without binarizing it."""
    if mask.ndim != 4 or mask.shape[1] != 1:
        raise ValueError("mask must have shape [B, 1, H, W]")
    height, width = latent_size[1], latent_size[0]
    return F.interpolate(
        mask,
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    ).clamp_(0.0, 1.0)


def weighted_noise_mse(
    prediction: Tensor,
    target: Tensor,
    mask: Tensor,
    inner_weight: float,
) -> Tensor:
    """Noise-prediction MSE with extra weight inside the cached inner-face mask."""
    if prediction.shape != target.shape:
        raise ValueError("prediction and target must have identical shapes")
    if mask.shape != prediction[:, :1].shape:
        raise ValueError("mask must have shape [B, 1, H, W]")
    if inner_weight < 0:
        raise ValueError("inner_weight must be non-negative")
    weight = 1.0 + inner_weight * mask.to(dtype=prediction.dtype)
    numerator = ((prediction.float() - target.float()).square() * weight.float()).sum()
    denominator = weight.float().sum() * prediction.shape[1]
    return numerator / denominator.clamp_min(1.0)


def encode_vae_latents(vae: Any, images: Tensor, *, deterministic: bool) -> Tensor:
    """Encode images using the Stable Diffusion latent scaling contract."""
    distribution = vae.encode(images).latent_dist
    latents = distribution.mode() if deterministic else distribution.sample()
    return latents * float(vae.config.scaling_factor)


def decode_vae_latents(vae: Any, latents: Tensor) -> Tensor:
    """Decode latents using the inverse Stable Diffusion scaling contract."""
    scaled = latents / float(vae.config.scaling_factor)
    return vae.decode(scaled).sample


def strength_run_name(strength: float) -> str:
    return f"controlnet_strength{strength:g}".replace(".", "p")


def diffusion_dtype(name: str) -> torch.dtype:
    try:
        return {"fp16": torch.float16, "bf16": torch.bfloat16}[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported diffusion precision: {name}") from exc


class ControlNetInpainter:
    """Thin inference wrapper around the Diffusers ControlNet inpainting pipeline."""

    def __init__(
        self,
        pretrained_model_path: str | Path,
        controlnet_path: str | Path,
        *,
        device: torch.device,
        dtype: torch.dtype,
        prompt: str,
        negative_prompt: str,
        diffusion_size: tuple[int, int],
        num_inference_steps: int,
        guidance_scale: float,
        conditioning_scale: float,
        eta: float,
        control_guidance_end: float = 1.0,
    ) -> None:
        if (isinstance(control_guidance_end, bool)
                or not isinstance(control_guidance_end, (int, float))
                or not 0 < control_guidance_end <= 1):
            raise ValueError("control_guidance_end must be within (0, 1]")
        try:
            from diffusers import (
                ControlNetModel,
                DDIMScheduler,
                StableDiffusionControlNetInpaintPipeline,
            )
        except ImportError as exc:  # pragma: no cover - exercised on the remote diffusion extra.
            raise RuntimeError(
                "M2-Core-2 requires the optional diffusion dependencies; install .[diffusion]"
            ) from exc
        controlnet = ControlNetModel.from_pretrained(
            str(controlnet_path),
            torch_dtype=dtype,
            local_files_only=True,
        )
        pipeline = StableDiffusionControlNetInpaintPipeline.from_pretrained(
            str(pretrained_model_path),
            controlnet=controlnet,
            torch_dtype=dtype,
            safety_checker=None,
            feature_extractor=None,
            requires_safety_checker=False,
            local_files_only=True,
        )
        pipeline.scheduler = DDIMScheduler.from_config(
            pipeline.scheduler.config,
            timestep_spacing="trailing",
        )
        pipeline.to(device)
        pipeline.set_progress_bar_config(disable=True)
        self.pipeline = pipeline
        self.device = device
        self.dtype = dtype
        self.prompt = prompt
        self.negative_prompt = negative_prompt
        self.diffusion_size = diffusion_size
        self.num_inference_steps = num_inference_steps
        self.guidance_scale = guidance_scale
        self.conditioning_scale = conditioning_scale
        self.eta = eta
        self.control_guidance_end = float(control_guidance_end)

    @torch.inference_mode()
    def generate(
        self,
        original: Tensor,
        hard_mask: Tensor,
        contour: Tensor,
        *,
        strength: float,
        generators: list[torch.Generator],
    ) -> Tensor:
        if not 0 <= strength <= 1:
            raise ValueError("strength must be within [0, 1]")
        if strength == 0:
            return original.clone()
        source_size = (original.shape[-1], original.shape[-2])
        image = resize_image_tensor(original, self.diffusion_size, mode="bicubic").clamp(0, 1)
        mask = resize_image_tensor(hard_mask, self.diffusion_size, mode="nearest")
        control = prepare_control_image(contour, self.diffusion_size)
        batch_size = len(original)
        result = self.pipeline(
            prompt=[self.prompt] * batch_size,
            negative_prompt=[self.negative_prompt] * batch_size,
            image=image,
            mask_image=mask,
            control_image=control,
            width=self.diffusion_size[0],
            height=self.diffusion_size[1],
            strength=float(strength),
            num_inference_steps=self.num_inference_steps,
            guidance_scale=self.guidance_scale,
            controlnet_conditioning_scale=self.conditioning_scale,
            control_guidance_start=0.0,
            control_guidance_end=self.control_guidance_end,
            eta=self.eta,
            generator=generators,
            output_type="pt",
        ).images
        if not isinstance(result, Tensor):
            result = torch.as_tensor(result)
        if result.ndim != 4:
            raise RuntimeError(f"Unexpected pipeline output shape: {tuple(result.shape)}")
        if result.shape[1] != 3 and result.shape[-1] == 3:
            result = result.permute(0, 3, 1, 2)
        result = result.to(device=self.device, dtype=original.dtype).clamp_(0.0, 1.0)
        return resize_image_tensor(result, source_size, mode="bicubic")
