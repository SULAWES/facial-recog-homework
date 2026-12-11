from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch

from facial_recog.models.anonymizer.controlnet import (
    ControlNetInpainter,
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


@pytest.mark.parametrize("end", [1.0, 0.75])
def test_inpainter_forwards_prompt_cfg_and_control_window(monkeypatch, end):
    calls = []

    class Pipeline:
        scheduler = SimpleNamespace(config={})

        def to(self, device):
            return self

        def set_progress_bar_config(self, **kwargs):
            pass

        def __call__(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(images=kwargs["image"])

    pipeline = Pipeline()
    monkeypatch.setitem(sys.modules, "diffusers", SimpleNamespace(
        ControlNetModel=SimpleNamespace(from_pretrained=lambda *a, **k: object()),
        DDIMScheduler=SimpleNamespace(from_config=lambda *a, **k: object()),
        StableDiffusionControlNetInpaintPipeline=SimpleNamespace(
            from_pretrained=lambda *a, **k: pipeline),
    ))
    runtime = ControlNetInpainter(
        "unused", "unused", device=torch.device("cpu"), dtype=torch.float32,
        prompt="portrait", negative_prompt="artifacts", diffusion_size=(16, 16),
        num_inference_steps=20, guidance_scale=4.5, conditioning_scale=1.0, eta=0,
        **({"control_guidance_end": end} if end != 1 else {}),
    )
    original = torch.rand(2, 3, 16, 16)
    mask = torch.ones(2, 1, 16, 16)
    generators = [torch.Generator().manual_seed(42+i) for i in range(2)]
    result = runtime.generate(original, mask, mask, strength=.8, generators=generators)
    assert torch.equal(result, original)
    call = calls[0]
    assert (call["width"], call["height"]) == (16, 16)
    assert call["prompt"] == ["portrait"]*2
    assert call["negative_prompt"] == ["artifacts"]*2
    assert call["guidance_scale"] == 4.5
    assert call["control_guidance_start"] == 0
    assert call["control_guidance_end"] == end
    assert call["generator"] is generators
    assert torch.equal(runtime.generate(original, mask, mask, strength=0,
                                        generators=generators), original)
    assert len(calls) == 1

def test_organ_conditions_preserve_subpixel_intensities():
    maps = torch.rand(1, 3, 512, 512)
    assert prepare_control_image(maps, (512, 512)) is maps
    with pytest.raises(ValueError, match="diffusion resolution"):
        prepare_control_image(maps, (256, 256))
