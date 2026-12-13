"""Expression-scale cGAN auxiliaries. Neither teacher is a formal M1/M3 evaluator."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from facial_recog.core.config import project_path

# Pin both local model files and the sole external Python module before loading.
VIT_CONFIG = "41a4c8a0f7408831d2d815e1ca99d4613ce81047532b2b421ea7c47f401e4b60"
VIT_WEIGHTS = "48acf03b1fd90ea45c5e91eb3be2f364cee1c1342639962bd4eae1eac2ad2f93"
GLINT_SOURCE = "40c1680b66b2501dbc532865f3fafabbf6ca8148c79cc7f5e22d95f6a3103133"
GLINT_WEIGHTS = "5f631718e783448b41631e15073bdc622eaeef56509bbad4e5085f23bd32db83"


def guidance_contract(settings: dict[str, Any]) -> dict[str, Any]:
    """Asset locations may move. Asset digests, input units and objectives may not."""
    contract = {
        "vit_config": VIT_CONFIG,
        "vit_weights": VIT_WEIGHTS,
        "vit_input": "locked_rgb_box_bilinear256_aa224_minus_one_to_one",
        "glint_source": GLINT_SOURCE,
        "glint_weights": GLINT_WEIGHTS,
        "glint_input": "five_point_theta_reflect224_aa112_minus_one_to_one",
        "condition": "detached_au12_vit_softmax7_alpha",
        "structure": "masked_rgb_mask_dilated_contour_brow_eye_mouth_subpixel_aa",
        "refinement": "residual_conv_pair_before_adain_four_skip_blocks",
        "distillation": "kl_original_to_final_at_temperature_batchmean",
        "privacy": "cosine_hinge_floor_plus_power_decay_positive_alpha_batchmean",
        "recovery": "one_minus_cosine_at_zero_batchmean",
        **{k: float(v) for k, v in settings.items() if k not in {"glint_root", "vit_dir"}},
    }
    if "eye_mouth_weight" in settings:
        contract["eye_mouth"] = "luma_dog1_7_3sigma_inner_square6_energy_ratio_1pct_region_mean"
    return contract


def _checked(path: Path, expected: str) -> Path:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Guidance asset SHA-256 mismatch: {path}")
    return path


def _load_vit(directory: Path) -> nn.Module:
    from safetensors.torch import load_file
    from transformers import ViTConfig, ViTForImageClassification

    spec = _checked(directory / "config.json", VIT_CONFIG)
    weights = _checked(directory / "model.safetensors", VIT_WEIGHTS)
    model = ViTForImageClassification(ViTConfig.from_json_file(str(spec)))
    model.load_state_dict(load_file(str(weights)), strict=True)
    return model


def _load_glint(root: Path) -> nn.Module:
    source = _checked(root / "Face-Adapter/third_party/insightface_backbone_conv.py", GLINT_SOURCE)
    weights = _checked(root / "adapter/third_party/insightface_glint360k.pth", GLINT_WEIGHTS)
    spec = importlib.util.spec_from_file_location("cgan_glint_backbone", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Missing Glint backbone: {source}")
    backbone = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backbone)
    model = backbone.iresnet100()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    return model


def locked_rgb_crop(canvas: Tensor, boxes: Tensor) -> Tensor:
    """Sample the original integer xyxy box, never redetect or use pixels outside it."""
    if canvas.ndim != 4 or canvas.shape[1:] != (3, 256, 256) or boxes.shape != (len(canvas), 4):
        raise ValueError("Expected 256px RGB canvases with matching face boxes")
    with torch.amp.autocast(device_type=canvas.device.type, enabled=False):
        bounds = boxes.float()
        left, right = bounds[:, :2], bounds[:, 2:]
        if not torch.all((left >= 0) & (left < right) & (right <= 256)):
            raise ValueError("Invalid locked face box")
        # Work in pixel-edge coordinates. Oversample to full canvas resolution
        # before the antialiased downsample, including for non-square boxes.
        axis = (torch.arange(256, device=canvas.device, dtype=torch.float32) + 0.5) / 256
        xy = left[:, None] + axis[None, :, None] * (right - left)[:, None]
        xy = xy.clamp(min=left[:, None] + 0.5, max=right[:, None] - 0.5)
        x, y = (xy / 128 - 1).unbind(-1)
        grid = torch.stack((x[:, None, :].expand(-1, 256, -1),
                            y[:, :, None].expand(-1, -1, 256)), dim=-1)
        crop = F.grid_sample(canvas.float(), grid, mode="bilinear", align_corners=False)
        return F.interpolate(crop, 224, mode="bilinear", align_corners=False, antialias=True)


def glint_input(canvas: Tensor, theta: Tensor) -> Tensor:
    """Use the same normalized five-point transform as the CASIA condition."""
    with torch.amp.autocast(device_type=canvas.device.type, enabled=False):
        grid = F.affine_grid(theta.float(), (len(canvas), 3, 224, 224), align_corners=False)
        face = F.grid_sample(
            canvas.float(), grid, mode="bilinear", padding_mode="reflection", align_corners=False
        )
        face = F.interpolate(face, 112, mode="bilinear", align_corners=False, antialias=True)
        return 2 * face - 1


def _gaussian(y: Tensor, sigma: int) -> Tensor:
    """Separable filter with symmetric support out to three standard deviations."""
    r = 3 * sigma
    axis = torch.arange(-r, r + 1, device=y.device, dtype=y.dtype)
    kernel = (-0.5 * (axis / sigma).square()).softmax(0).reshape(1, 1, 1, -1)
    row = F.conv2d(F.pad(y, (r, r, 0, 0), mode="reflect"), kernel)
    return F.conv2d(F.pad(row, (0, 0, r, r), mode="reflect"), kernel.transpose(-2, -1))


def _luma_band(rgb: Tensor) -> Tensor:
    x = rgb.float()
    y = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    return _gaussian(y, 1) - _gaussian(y, 7)


def eye_mouth_loss(final: Tensor, original: Tensor, organs: Tensor, mask: Tensor) -> Tensor:
    """Energy-normalized band error per region, then per image. Only for supervision.

    The cached canvas maps are ordered brow, eyes, mouth. Expand the latter two
    by six pixels, clipping support to the hard inner face. Empty regions are
    skipped. An image with neither region contributes zero to the batch mean.
    """
    if (
        final.ndim != 4 or final.shape[1:] != (3, 256, 256)
        or original.shape != final.shape or organs.shape != final.shape
        or mask.shape != final[:, :1].shape
    ):
        raise ValueError("Expected matching 256px RGB canvases, organ maps and inner-face mask")
    with torch.amp.autocast(device_type=final.device.type, enabled=False):
        prediction = _luma_band(final)
        with torch.no_grad():
            target = _luma_band(original)
            regions = (organs[:, 1:] > 0).float()
            horizontal = F.max_pool2d(regions, (1, 13), 1, (0, 6))
            weights = F.max_pool2d(horizontal, (13, 1), 1, (6, 0)) * mask.float()
            area = weights.sum((2, 3))
        error = (weights * (prediction - target).square()).sum((2, 3))
        energy = (weights * (prediction.square() + target.square())).sum((2, 3))
        # Stabilize flat regions with 1% of full-range luminance in RMS units.
        ratios = error / (energy + 0.01**2 * area).clamp_min(1e-8)
        count = (area > 0).sum(1).clamp_min(1)
        return (ratios.sum(1) / count).mean()


class ExpressionGuidance(nn.Module):
    """One detached source pass per batch. The final composite keeps image gradients."""

    def __init__(self, settings: dict[str, Any], vit: nn.Module, glint: nn.Module | None):
        super().__init__()
        self.settings = dict(settings)
        self.vit = vit
        self.glint = glint
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> ExpressionGuidance:
        super().train(False)
        return self

    def _logits(self, pixels: Tensor, batch: dict[str, Tensor]) -> Tensor:
        crop = locked_rgb_crop(pixels, batch["face_box"])
        return self.vit(2 * crop - 1).logits.float() / self.settings["temperature"]

    def _identity(self, pixels: Tensor, batch: dict[str, Tensor]) -> Tensor:
        if self.glint is None:
            raise RuntimeError("Training guidance requires the Glint teacher")
        features = self.glint(glint_input(pixels, batch["aux_theta"]), return_id512=True)
        return F.normalize(features.float(), dim=1)

    @torch.no_grad()
    def prepare(self, batch: dict[str, Tensor]) -> None:
        batch["emotion"] = self._logits(batch["image"], batch).softmax(1)
        if self.glint is not None:
            batch["glint_original"] = self._identity(batch["image"], batch)

    def losses(
        self, final: Tensor, batch: dict[str, Tensor], alpha: Tensor
    ) -> dict[str, Tensor]:
        target = batch["emotion"]
        source = batch["glint_original"]
        if target.requires_grad or source.requires_grad:
            raise ValueError("Guidance targets must be detached")
        logits = self._logits(final, batch)
        distillation = F.kl_div(logits.log_softmax(1), target, reduction="batchmean")
        similarity = (self._identity(final, batch) * source).sum(1)
        margin = self.settings["privacy_margin"]
        bound = margin + (1 - margin) * (1 - alpha.float()).pow(self.settings["privacy_power"])
        active = alpha > 1e-6
        privacy = (F.relu(similarity - bound) * active).mean()
        recovery = ((1 - similarity) * ~active).mean()
        weighted = (
            self.settings["distillation_weight"] * distillation
            + self.settings["privacy_weight"] * privacy
            + self.settings["recovery_weight"] * recovery
        )
        extra = {}
        if "eye_mouth_weight" in self.settings:
            error = eye_mouth_loss(final, batch["image"], batch["organs"], batch["mask"])
            weighted = weighted + self.settings["eye_mouth_weight"] * error
            extra["eye_mouth"] = error
        return {
            **extra,
            "guidance_weighted": weighted,
            "emotion_kl": distillation,
            "emotion_agreement": (logits.argmax(1) == target.argmax(1)).float().mean(),
            "glint_cosine": similarity.mean(),
            "glint_bound": bound.mean(),
            "glint_violation": (active & (similarity > bound)).float().mean(),
            "glint_push": privacy,
            "glint_recovery": recovery,
        }


def build_guidance(
    config: dict[str, Any], root: Path, device: torch.device, *, training: bool
) -> ExpressionGuidance | None:
    if "guidance" not in config:
        return None
    settings = config["guidance"]
    with torch.random.fork_rng(devices=[]):
        vit = _load_vit(project_path(settings["vit_dir"], root))
        glint = _load_glint(project_path(settings["glint_root"], root)) if training else None
    return ExpressionGuidance(settings, vit, glint).to(device)
