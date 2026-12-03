from __future__ import annotations

import torch

from facial_recog.models.anonymizer.controlnet import (
    decode_vae_latents,
    encode_vae_latents,
    prepare_control_image,
    prepare_latent_mask,
    resize_image_tensor,
    strength_run_name,
    weighted_noise_mse,
)


class _LatentDistribution:
    def mode(self) -> torch.Tensor:
        return torch.ones(1, 4, 2, 2)

    def sample(self) -> torch.Tensor:
        return torch.full((1, 4, 2, 2), 3.0)


class _DummyVAE:
    class Config:
        scaling_factor = 0.5

    config = Config()

    def __init__(self) -> None:
        self.decoded: torch.Tensor | None = None

    def encode(self, images: torch.Tensor) -> object:
        del images
        return type("Encoded", (), {"latent_dist": _LatentDistribution()})()

    def decode(self, latents: torch.Tensor) -> object:
        self.decoded = latents
        return type("Decoded", (), {"sample": latents})()


def test_controlnet_tensor_preparation_preserves_contracts() -> None:
    image = torch.rand(2, 3, 32, 32)
    resized = resize_image_tensor(image, (64, 64))
    assert resized.shape == (2, 3, 64, 64)

    contour = torch.zeros(2, 1, 32, 32)
    contour[:, :, 8:24, 8:24] = 1
    control = prepare_control_image(contour, (64, 64))
    assert control.shape == (2, 3, 64, 64)
    assert set(control.unique().tolist()) == {0.0, 1.0}

    mask = prepare_latent_mask(contour, (8, 8))
    assert mask.shape == (2, 1, 8, 8)
    assert torch.all((0 <= mask) & (mask <= 1))


def test_weighted_noise_mse_weights_inner_face() -> None:
    target = torch.zeros(1, 4, 2, 2)
    prediction = torch.zeros_like(target)
    prediction[:, :, 0, 0] = 1
    mask = torch.zeros(1, 1, 2, 2)
    mask[:, :, 0, 0] = 1
    unweighted = weighted_noise_mse(prediction, target, mask, inner_weight=0)
    weighted = weighted_noise_mse(prediction, target, mask, inner_weight=3)
    assert torch.isclose(unweighted, torch.tensor(0.25))
    assert weighted > unweighted


def test_controlnet_strength_run_name_is_path_safe() -> None:
    assert strength_run_name(0.0) == "controlnet_strength0"
    assert strength_run_name(0.25) == "controlnet_strength0p25"


def test_vae_helpers_apply_stable_diffusion_scaling_factor() -> None:
    vae = _DummyVAE()
    deterministic = encode_vae_latents(vae, torch.zeros(1, 3, 16, 16), deterministic=True)
    stochastic = encode_vae_latents(vae, torch.zeros(1, 3, 16, 16), deterministic=False)
    assert torch.all(deterministic == 0.5)
    assert torch.all(stochastic == 1.5)
    decoded = decode_vae_latents(vae, deterministic)
    assert vae.decoded is not None
    assert torch.all(vae.decoded == 1.0)
    assert torch.equal(decoded, vae.decoded)
