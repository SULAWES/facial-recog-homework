# LibreFace-derived architecture; USC copyright/license: third_party/LibreFace_LICENSE.rst.
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

AU_ORDER = (1, 2, 4, 5, 6, 9, 12, 15, 17, 20, 25, 26)
LIBREFACE_REVISION = "b98b2598f2ef14979f17a71b8fd280326d4d9748"
AU_PREPROCESSING = "libreface_quad512_bilinear_zero_aa256_crop224_imagenet_v1"


def au_preprocess(canvas: Tensor, quad: Tensor) -> Tensor:
    """Differentiable, geometry-locked RGB preprocessing, always in FP32.

    This version uses zero padding and antialiased bilinear downsampling. It is
    an audited approximation to LibreFace's PIL padding/blur/Lanczos pipeline,
    not a pixel-identical implementation. Both loss branches use this version.
    """
    if canvas.ndim != 4 or canvas.shape[1] != 3:
        raise ValueError("AU canvas must have shape [B, 3, H, W]")
    if quad.shape != (canvas.shape[0], 4, 2):
        raise ValueError("AU quad must have shape [B, 4, 2]")
    with torch.amp.autocast(device_type=canvas.device.type, enabled=False):
        pixels = canvas.float()
        corners = quad.to(device=canvas.device, dtype=torch.float32)
        coordinate = (torch.arange(512, device=canvas.device, dtype=torch.float32) + 0.5) / 512
        v, u = torch.meshgrid(coordinate, coordinate, indexing="ij")
        positions = (
            corners[:, None, None, 0]
            + u[None, :, :, None] * (corners[:, 3] - corners[:, 0])[:, None, None]
            + v[None, :, :, None] * (corners[:, 1] - corners[:, 0])[:, None, None]
        )
        size = pixels.new_tensor((pixels.shape[3], pixels.shape[2]))
        grid = 2.0 * (positions + 0.5) / size - 1.0
        aligned = F.grid_sample(
            pixels, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )
        aligned = F.interpolate(
            aligned, size=(256, 256), mode="bilinear", align_corners=False, antialias=True
        )[:, :, 16:240, 16:240]
        mean = pixels.new_tensor((0.485, 0.456, 0.406))[None, :, None, None]
        std = pixels.new_tensor((0.229, 0.224, 0.225))[None, :, None, None]
        return (aligned - mean) / std


class _LibreFaceRepVGG(nn.Module):
    """Checkpoint-compatible bottom model from ihp-lab/LibreFace (FG 2026).

    Source: AU_Recognition/models/RepVGG.py at LIBREFACE_REVISION.
    Retains its ImageNet classifier followed by the 1000->512 projection.
    Complete task weights replace initialization; no backbone download occurs.
    """

    def __init__(self) -> None:
        super().__init__()
        try:
            import timm
        except ImportError as error:
            raise RuntimeError("AU supervision requires timm==1.0.9 (generative extra)") from error
        if timm.__version__ != "1.0.9":
            raise RuntimeError("LibreFace AU weights were verified with timm==1.0.9")
        self.encoder = timm.create_model("repvgg_a0", pretrained=False)
        classifier = self.encoder.get_classifier()
        self.encoder.head.fc = nn.Sequential(classifier, nn.Linear(classifier.out_features, 512))
        self.classifier = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.1),
            nn.Linear(128, len(AU_ORDER)),
        )

    def forward(self, images: Tensor) -> Tensor:
        return self.classifier(self.encoder(images).reshape(images.shape[0], -1))


class LibreFaceAUTeacher(nn.Module):
    """Frozen FP32 AU regressor; raw normalized units, without sigmoid/clipping."""

    def __init__(self, checkpoint: str | Path, checkpoint_sha256: str) -> None:
        super().__init__()
        path = Path(checkpoint)
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        actual_sha256 = digest.hexdigest()
        if actual_sha256 != checkpoint_sha256:
            raise ValueError(f"AU checkpoint SHA-256 mismatch: {path}")
        # The auxiliary model must not alter the GAN/data-loader random sequence.
        with torch.random.fork_rng(devices=[]):
            self.model = _LibreFaceRepVGG()
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state["model"], strict=True)
        if any(not bool(torch.isfinite(p).all()) for p in self.model.state_dict().values()):
            raise ValueError("AU checkpoint contains non-finite tensors")
        self.metadata: dict[str, Any] = {
            "architecture": "libreface_repvgg_a0",
            "checkpoint_sha256": actual_sha256,
            "source_revision": LIBREFACE_REVISION,
            "timm_version": "1.0.9",
            "au_order": list(AU_ORDER),
            "output_scale": "raw_normalized",
            "preprocessing": AU_PREPROCESSING,
            "precision": "fp32",
            "loss": "mean_l1_all_samples_all_aus",
        }
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> LibreFaceAUTeacher:
        super().train(False)
        return self

    def forward(self, canvas: Tensor, quad: Tensor) -> Tensor:
        with torch.amp.autocast(device_type=canvas.device.type, enabled=False):
            return self.model(au_preprocess(canvas, quad))
