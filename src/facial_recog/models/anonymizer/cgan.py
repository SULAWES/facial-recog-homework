from __future__ import annotations

import hashlib
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.utils import spectral_norm

from facial_recog.models.anonymizer.au import AU_ORDER
from facial_recog.preprocessing.au_regions import AU_REGION_UNITS


def l2_normalize(features: Tensor, eps: float = 1e-8) -> Tensor:
    return F.normalize(features, p=2, dim=1, eps=eps)


def spherical_interpolate(start: Tensor, end: Tensor, alpha: Tensor) -> Tensor:
    """Stable batched Slerp on unit embeddings for alpha shaped [B] or [B, 1]."""
    if start.shape != end.shape or start.ndim != 2:
        raise ValueError("Slerp endpoints must have matching [B, D] shapes")
    if alpha.ndim == 1:
        alpha = alpha[:, None]
    if alpha.shape != (start.shape[0], 1):
        raise ValueError("alpha must have shape [B] or [B, 1]")
    left = l2_normalize(start)
    right = l2_normalize(end)
    cosine = (left * right).sum(dim=1, keepdim=True).clamp(-1.0, 1.0)
    angle = torch.acos(cosine)
    sine = torch.sin(angle)
    linear = l2_normalize((1.0 - alpha) * left + alpha * right)
    spherical = (
        torch.sin((1.0 - alpha) * angle) / sine.clamp_min(1e-6) * left
        + torch.sin(alpha * angle) / sine.clamp_min(1e-6) * right
    )
    use_linear = sine.abs() < 1e-4
    return l2_normalize(torch.where(use_linear, linear, spherical))


def sample_alpha(
    batch_size: int,
    *,
    zero_probability: float,
    one_probability: float,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> Tensor:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if zero_probability < 0 or one_probability < 0:
        raise ValueError("alpha endpoint probabilities must be non-negative")
    if zero_probability + one_probability > 1:
        raise ValueError("alpha endpoint probabilities must not sum above one")
    choices = torch.rand(batch_size, device=device, generator=generator)
    alpha = torch.rand(batch_size, device=device, generator=generator)
    alpha = torch.where(choices < zero_probability, torch.zeros_like(alpha), alpha)
    alpha = torch.where(
        choices >= 1.0 - one_probability,
        torch.ones_like(alpha),
        alpha,
    )
    return alpha


def select_proxy_embeddings(
    original: Tensor,
    prototypes: Tensor,
    maximum_similarity: float,
    *,
    random: bool,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Select a sufficiently dissimilar proxy, falling back to the least similar center."""
    source = l2_normalize(original)
    centers = l2_normalize(prototypes)
    similarities = source @ centers.T
    eligible = similarities <= maximum_similarity
    fallback = similarities.argmin(dim=1)
    selected: list[Tensor] = []
    for row in range(len(source)):
        candidates = eligible[row].nonzero(as_tuple=False).flatten()
        if len(candidates) == 0:
            index = fallback[row]
        elif random:
            offset = torch.randint(
                len(candidates),
                (),
                device=candidates.device,
                generator=generator,
            )
            index = candidates[offset]
        else:
            index = candidates[0]
        selected.append(centers[index])
    return torch.stack(selected)


def select_path_proxy_embeddings(
    original: Tensor,
    prototypes: Tensor,
    maximum_similarity: float,
    paths: Sequence[str],
    seed: int,
) -> Tensor:
    """Stable per-image draw among eligible proxies, shared by Val and inference.

    No global RNG, alpha, sample position or batch size enters the draw. Eligibility
    is computed in FP32 from the supplied embeddings; the least similar center is
    the fallback when no center passes the calibrated threshold.
    """
    if len(paths) != len(original) or not all(isinstance(p, str) and p for p in paths):
        raise ValueError("Proxy selection requires one non-empty path per image")
    with torch.amp.autocast(device_type=original.device.type, enabled=False):
        centers = l2_normalize(prototypes.float())
        similarities = l2_normalize(original.float()) @ centers.T
    selected = []
    for row, path in enumerate(paths):
        candidates = (similarities[row] <= maximum_similarity).nonzero().flatten()
        if len(candidates):
            key = f"{seed}\0{path.replace(chr(92), '/')}".encode()
            draw = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
            index = candidates[draw % len(candidates)]
        else:
            index = similarities[row].argmin()
        selected.append(centers[index])
    return torch.stack(selected)


class AdaptiveInstanceNorm(nn.Module):
    def __init__(
        self, channels: int, condition_dim: int, *, expression: bool = False,
        spatial_expression: bool = False,
    ) -> None:
        super().__init__()
        self.spatial_expression = spatial_expression
        if spatial_expression and not expression:
            raise ValueError("Spatial modulation requires an AU expression branch")
        self.normalization = nn.InstanceNorm2d(channels, affine=False, eps=1e-5)
        self.style = nn.Linear(condition_dim, channels * 2)
        self.expression_style = nn.Linear(condition_dim, channels * 2) if expression else None
        if self.expression_style is not None:
            nn.init.zeros_(self.expression_style.weight)
            nn.init.zeros_(self.expression_style.bias)
        nn.init.zeros_(self.style.weight)
        with torch.no_grad():
            self.style.bias[:channels].fill_(1.0)
            self.style.bias[channels:].zero_()

    def forward(
        self, inputs: Tensor, condition: Tensor, expression_condition: Tensor | None = None,
        expression_regions: Tensor | None = None,
    ) -> Tensor:
        scale, shift = self.style(condition).chunk(2, dim=1)
        normalized = self.normalization(inputs)
        if self.spatial_expression:
            if expression_condition is None or expression_condition.ndim != 3:
                raise ValueError("Spatial AU modulation requires per-region conditions")
            if (
                expression_regions is None or expression_regions.ndim != 4
                or expression_regions.shape[:2] != (inputs.shape[0], expression_condition.shape[1])
            ):
                raise ValueError("Spatial AU modulation requires matching region maps")
            regions = F.interpolate(
                expression_regions.float(), size=inputs.shape[-2:],
                mode="bilinear", align_corners=False, antialias=True,
            ).to(inputs.dtype)
            au_scale, au_shift = self.expression_style(expression_condition).chunk(2, dim=-1)
            spatial_scale = torch.einsum("brc,brhw->bchw", au_scale, regions)
            spatial_shift = torch.einsum("brc,brhw->bchw", au_shift, regions)
            return (
                normalized * (scale[:, :, None, None] + spatial_scale)
                + shift[:, :, None, None] + spatial_shift
            )
        if self.expression_style is not None:
            if expression_condition is None:
                raise ValueError("Missing independent AU condition")
            au_scale, au_shift = self.expression_style(expression_condition).chunk(2, dim=1)
            scale, shift = scale + au_scale, shift + au_shift
        return normalized * scale[:, :, None, None] + shift[:, :, None, None]


class DownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, *, normalize: bool) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1)
        ]
        if normalize:
            layers.append(nn.InstanceNorm2d(out_channels, affine=True))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, inputs: Tensor) -> Tensor:
        return self.block(inputs)


class ConditionalUpBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        condition_dim: int,
        *,
        expression: bool = False,
        spatial_expression: bool = False,
        refine: bool = False,
    ) -> None:
        super().__init__()
        self.convolution = nn.Conv2d(
            in_channels + skip_channels,
            out_channels,
            kernel_size=3,
            padding=1,
        )
        self.refinement = (
            nn.Sequential(
                nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
                nn.InstanceNorm2d(out_channels, affine=True),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(out_channels, out_channels, 3, padding=1),
            )
            if refine else None
        )
        self.adain = AdaptiveInstanceNorm(
            out_channels, condition_dim, expression=expression,
            spatial_expression=spatial_expression,
        )

    def forward(
        self,
        inputs: Tensor,
        condition: Tensor,
        skip: Tensor | None = None,
        expression_condition: Tensor | None = None,
        expression_regions: Tensor | None = None,
    ) -> Tensor:
        output = F.interpolate(inputs, scale_factor=2.0, mode="bilinear", align_corners=False)
        if skip is not None:
            output = torch.cat((output, skip), dim=1)
        output = self.convolution(output)
        if self.refinement is not None:
            output = output + self.refinement(output)
        return F.leaky_relu(
            self.adain(output, condition, expression_condition, expression_regions),
            0.2, inplace=True,
        )


class ConditionalUNetGenerator(nn.Module):
    """U-Net generator with a continuous identity condition injected by AdaIN."""

    def __init__(
        self,
        *,
        embedding_dim: int = 512,
        condition_dim: int = 256,
        base_channels: int = 32,
        au_dim: int = 0,
        spatial_au: bool = False,
        rgb_input: str = "masked_rgb",
        skip_gate: str = "none",
        expression_scale: bool = False,
    ) -> None:
        super().__init__()
        if rgb_input not in {"masked_rgb", "full_rgb"}:
            raise ValueError("Unsupported generator RGB input mode")
        self.rgb_input = rgb_input
        if skip_gate not in {"none", "alpha_inner_face"}:
            raise ValueError("Unsupported generator skip gate")
        if skip_gate != "none" and rgb_input != "full_rgb":
            raise ValueError("Inner-face skip gating requires full RGB input")
        self.skip_gate = skip_gate
        c = base_channels
        if au_dim not in (0, 12):
            raise ValueError("Generator AU condition must have 12 dimensions or be disabled")
        self.au_dim = au_dim
        self.spatial_au = spatial_au
        self.expression_scale = expression_scale
        if expression_scale and (rgb_input != "masked_rgb" or spatial_au or au_dim != 12):
            raise ValueError("Expression scaling requires masked RGB with global AU conditioning")
        if spatial_au:
            if au_dim != 12:
                raise ValueError("Spatial AU conditioning requires 12 raw AU values")
            self.register_buffer(
                "au_region_routing",
                torch.tensor(
                    [[float(au in group) for au in AU_ORDER] for group in AU_REGION_UNITS]
                ),
            )
        self.condition = nn.Sequential(
            nn.Linear(embedding_dim, condition_dim),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(condition_dim, condition_dim),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.expression_condition = (
            nn.Sequential(
                nn.Linear(au_dim + (8 if expression_scale else 0), condition_dim),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Linear(condition_dim, condition_dim),
                nn.LeakyReLU(0.2, inplace=True),
            )
            if au_dim
            else None
        )
        self.down1 = DownBlock(8 if expression_scale else 5, c, normalize=False)
        self.down2 = DownBlock(c, c * 2, normalize=True)
        self.down3 = DownBlock(c * 2, c * 4, normalize=True)
        self.down4 = DownBlock(c * 4, c * 8, normalize=True)
        self.bottleneck = DownBlock(c * 8, c * 8, normalize=True)
        self.bottleneck_style = AdaptiveInstanceNorm(
            c * 8, condition_dim, expression=bool(au_dim) and not spatial_au,
        )
        modulation = {"expression": bool(au_dim), "spatial_expression": spatial_au}
        skip_blocks = {**modulation, "refine": expression_scale}
        self.up1 = ConditionalUpBlock(c * 8, c * 8, c * 8, condition_dim, **skip_blocks)
        self.up2 = ConditionalUpBlock(c * 8, c * 4, c * 4, condition_dim, **skip_blocks)
        self.up3 = ConditionalUpBlock(c * 4, c * 2, c * 2, condition_dim, **skip_blocks)
        self.up4 = ConditionalUpBlock(c * 2, c, c, condition_dim, **skip_blocks)
        self.up5 = ConditionalUpBlock(c, 0, c, condition_dim, **modulation)
        self.output = nn.Conv2d(c, 3, kernel_size=3, padding=1)
        self.apply(self._initialize)
        for module in self.modules():
            if isinstance(module, AdaptiveInstanceNorm):
                nn.init.zeros_(module.style.weight)
                with torch.no_grad():
                    channels = module.style.bias.numel() // 2
                    module.style.bias[:channels].fill_(1.0)
                    module.style.bias[channels:].zero_()
                if module.expression_style is not None:
                    nn.init.zeros_(module.expression_style.weight)
                    nn.init.zeros_(module.expression_style.bias)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(
        self,
        rgb: Tensor,
        inner_face_mask: Tensor,
        expression_contour: Tensor,
        identity_condition: Tensor,
        au_condition: Tensor | None = None,
        au_regions: Tensor | None = None,
        *,
        alpha: Tensor | None = None,
        emotion: Tensor | None = None,
        organs: Tensor | None = None,
    ) -> Tensor:
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError("rgb must have shape [B, 3, H, W]")
        if inner_face_mask.shape != rgb[:, :1].shape:
            raise ValueError("inner_face_mask must have shape [B, 1, H, W]")
        if expression_contour.shape != inner_face_mask.shape:
            raise ValueError("expression_contour must match inner_face_mask")
        if self.skip_gate != "none" or self.expression_scale:
            if alpha is None or alpha.shape != (rgb.shape[0],):
                raise ValueError("Generator requires alpha with shape [B]")
            if not torch.isfinite(alpha).all() or ((alpha < 0) | (alpha > 1)).any():
                raise ValueError("Generator requires finite alpha in [0, 1]")
        if self.expression_scale:
            if organs is None or organs.shape != rgb.shape:
                raise ValueError("Expected three canvas-aligned organ maps")
            if emotion is None or emotion.shape != (rgb.shape[0], 7) or emotion.requires_grad:
                raise ValueError("Expected a detached seven-class emotion distribution")
            expression_contour = torch.cat((expression_contour, organs), dim=1)
        elif emotion is not None or organs is not None:
            raise ValueError("Extra expression inputs require the expression-scale generator")
        style = self.condition(identity_condition)
        if self.spatial_au:
            expected = (rgb.shape[0], len(AU_REGION_UNITS), *rgb.shape[-2:])
            if au_regions is None or au_regions.shape != expected:
                raise ValueError("Spatial AU generator requires canvas-aligned AU regions")
        elif au_regions is not None:
            raise ValueError("Global AU generator does not accept AU regions")
        expression_style = None
        if self.expression_condition is not None:
            if au_condition is None or au_condition.shape != (rgb.shape[0], self.au_dim):
                raise ValueError("Expected raw AU condition with shape [B, 12]")
            region_input = (
                au_condition[:, None, :] * self.au_region_routing[None]
                if self.spatial_au else au_condition
            )
            if self.expression_scale:
                region_input = torch.cat((au_condition, emotion, alpha[:, None]), dim=1)
            expression_style = self.expression_condition(region_input)
        elif au_condition is not None:
            raise ValueError("Legacy generator does not accept an AU condition")
        encoded1, encoded2, encoded3, encoded4, bottleneck = self.encode_paths(
            rgb, inner_face_mask, expression_contour,
        )
        bottleneck = F.leaky_relu(
            self.bottleneck_style(
                bottleneck, style, None if self.spatial_au else expression_style,
            ),
            0.2,
            inplace=True,
        )
        # Gate decoder shortcuts only: the deep encoder always sees the full RGB.
        if self.skip_gate == "alpha_inner_face":
            encoded1, encoded2, encoded3, encoded4 = (
                self.gate_skip(skip, inner_face_mask, alpha)
                for skip in (encoded1, encoded2, encoded3, encoded4)
            )
        output = self.up1(bottleneck, style, encoded4, expression_style, au_regions)
        output = self.up2(output, style, encoded3, expression_style, au_regions)
        output = self.up3(output, style, encoded2, expression_style, au_regions)
        output = self.up4(output, style, encoded1, expression_style, au_regions)
        output = self.up5(
            output, style, expression_condition=expression_style, expression_regions=au_regions,
        )
        return torch.sigmoid(self.output(output))

    def encode_paths(self, rgb: Tensor, mask: Tensor, contour: Tensor) -> tuple[Tensor, ...]:
        encoded1 = self.down1(torch.cat((rgb, mask, contour), dim=1))
        encoded2 = self.down2(encoded1)
        encoded3 = self.down3(encoded2)
        encoded4 = self.down4(encoded3)
        return encoded1, encoded2, encoded3, encoded4, self.bottleneck(encoded4)

    @staticmethod
    def gate_skip(skip: Tensor, mask: Tensor, alpha: Tensor) -> Tensor:
        region = F.interpolate(
            mask.float(), size=skip.shape[-2:], mode="bilinear",
            align_corners=False, antialias=True,
        )
        gain = 1.0 - alpha.float()[:, None, None, None] * region
        return skip * gain.to(skip.dtype)


class StructureRGBBottleneckGenerator(ConditionalUNetGenerator):
    """Ungated structure skips; full RGB contributes only at the deep bottleneck."""

    def __init__(
        self, *, embedding_dim: int = 512, condition_dim: int = 256,
        base_channels: int = 32, rgb_semantic_channels: int = 16,
    ) -> None:
        if isinstance(rgb_semantic_channels, bool) or not isinstance(rgb_semantic_channels, int):
            raise ValueError("RGB semantic channels must be a positive integer")
        if rgb_semantic_channels <= 0:
            raise ValueError("RGB semantic channels must be a positive integer")
        super().__init__(
            embedding_dim=embedding_dim, condition_dim=condition_dim,
            base_channels=base_channels, au_dim=12, rgb_input="full_rgb", skip_gate="none",
        )
        self.rgb_semantic_channels = rgb_semantic_channels
        c = rgb_semantic_channels
        self.rgb_encoder = nn.Sequential(
            DownBlock(3, c, normalize=False),
            DownBlock(c, c * 2, normalize=True),
            DownBlock(c * 2, c * 4, normalize=True),
            DownBlock(c * 4, c * 8, normalize=True),
            DownBlock(c * 8, c * 8, normalize=True),
        )
        self.bottleneck_fusion = nn.Conv2d((base_channels + c) * 8, base_channels * 8, 1)
        self.rgb_encoder.apply(self._initialize)
        self.bottleneck_fusion.apply(self._initialize)

    def encode_paths(self, rgb: Tensor, mask: Tensor, contour: Tensor) -> tuple[Tensor, ...]:
        *skips, structure = super().encode_paths(rgb * (1.0 - mask), mask, contour)
        semantic = self.rgb_encoder(rgb)
        fused = self.bottleneck_fusion(torch.cat((structure, semantic), dim=1))
        return *skips, fused


class PatchDiscriminator(nn.Module):
    def __init__(self, base_channels: int = 64, layers: int = 4) -> None:
        super().__init__()
        if layers < 2:
            raise ValueError("PatchDiscriminator requires at least two layers")
        blocks: list[nn.Module] = []
        in_channels = 3
        for index in range(layers):
            out_channels = min(base_channels * (2**index), base_channels * 8)
            stride = 1 if index == layers - 1 else 2
            blocks.extend(
                (
                    spectral_norm(
                        nn.Conv2d(
                            in_channels,
                            out_channels,
                            kernel_size=4,
                            stride=stride,
                            padding=1,
                        )
                    ),
                    nn.LeakyReLU(0.2, inplace=True),
                )
            )
            in_channels = out_channels
        blocks.append(spectral_norm(nn.Conv2d(in_channels, 1, kernel_size=3, padding=1)))
        self.network = nn.Sequential(*blocks)

    def forward(self, inputs: Tensor) -> Tensor:
        return self.network(inputs)


def masked_channel_statistics(
    image: Tensor,
    mask: Tensor,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor]:
    weight = mask.sum(dim=(2, 3), keepdim=True).clamp_min(eps)
    mean = (image * mask).sum(dim=(2, 3), keepdim=True) / weight
    variance = ((image - mean).square() * mask).sum(dim=(2, 3), keepdim=True) / weight
    return mean, torch.sqrt(variance + eps)


def compose_inner_face(
    prediction: Tensor,
    original: Tensor,
    soft_mask: Tensor,
    *,
    align_color: bool,
) -> Tensor:
    """Differentiably color-align and composite the prediction into the final image."""
    if prediction.shape != original.shape:
        raise ValueError("prediction and original must have identical shapes")
    if soft_mask.shape != original[:, :1].shape:
        raise ValueError("soft_mask must have shape [B, 1, H, W]")
    changed = prediction
    if align_color:
        predicted_mean, predicted_std = masked_channel_statistics(prediction, soft_mask)
        original_mean, original_std = masked_channel_statistics(original, soft_mask)
        changed = (prediction - predicted_mean) * (original_std / predicted_std.clamp_min(1e-4))
        changed = (changed + original_mean).clamp(0.0, 1.0)
    return changed * soft_mask + original * (1.0 - soft_mask)


def image_gradients(image: Tensor) -> tuple[Tensor, Tensor]:
    channels = image.shape[1]
    dtype = image.dtype
    device = image.device
    kernel_x = image.new_tensor(((-1, 0, 1), (-2, 0, 2), (-1, 0, 1))).view(1, 1, 3, 3)
    kernel_y = kernel_x.transpose(2, 3)
    repeated_x = kernel_x.to(device=device, dtype=dtype).repeat(channels, 1, 1, 1)
    repeated_y = kernel_y.to(device=device, dtype=dtype).repeat(channels, 1, 1, 1)
    return (
        F.conv2d(image, repeated_x, padding=1, groups=channels),
        F.conv2d(image, repeated_y, padding=1, groups=channels),
    )


def expression_gradient_loss(generated: Tensor, original: Tensor, contour: Tensor) -> Tensor:
    generated_x, generated_y = image_gradients(generated)
    original_x, original_y = image_gradients(original)
    weight = contour.expand_as(generated)
    denominator = weight.sum().clamp_min(1.0)
    return (
        ((generated_x - original_x).abs() + (generated_y - original_y).abs()) * weight
    ).sum() / denominator


def expression_gradient_per_sample(generated: Tensor, original: Tensor, contour: Tensor) -> Tensor:
    """RGB Sobel error per image, normalized before applying any alpha weight.

    Keep the legacy pooled reduction above unchanged. FP32 prevents the contour
    pixel count and Sobel reductions from losing precision under BF16 training.
    Empty contours contribute zero; alpha weights never enter the denominator.
    """
    if generated.ndim != 4 or generated.shape != original.shape:
        raise ValueError("Expression images must have identical NxCxHxW shapes")
    if contour.shape != generated[:, :1].shape:
        raise ValueError("Expression contour must have shape Nx1xHxW")
    with torch.amp.autocast(device_type=generated.device.type, enabled=False):
        generated_x, generated_y = image_gradients(generated.float())
        original_x, original_y = image_gradients(original.float())
        weight = contour.float()
        error = (generated_x - original_x).abs() + (generated_y - original_y).abs()
        denominator = weight.sum((1, 2, 3)) * generated.shape[1]
        return (error * weight).sum((1, 2, 3)) / denominator.clamp_min(1.0)


def apply_adaptive_augmentation(
    images: Tensor,
    probability: float,
    *,
    brightness: float,
    contrast: float,
) -> Tensor:
    """Small differentiable ADA subset: horizontal flip, brightness and contrast."""
    if probability <= 0:
        return images
    batch = images.shape[0]
    device = images.device
    flip = torch.rand(batch, 1, 1, 1, device=device) < probability
    output = torch.where(flip, torch.flip(images, dims=(3,)), images)
    use_color = torch.rand(batch, 1, 1, 1, device=device) < probability
    brightness_delta = (torch.rand(batch, 1, 1, 1, device=device) * 2 - 1) * brightness
    contrast_scale = 1.0 + (torch.rand(batch, 1, 1, 1, device=device) * 2 - 1) * contrast
    mean = output.mean(dim=(2, 3), keepdim=True)
    changed = (output - mean) * contrast_scale + mean + brightness_delta
    return torch.where(use_color, changed, output).clamp(0.0, 1.0)


class AuxiliaryFaceEncoder(nn.Module):
    """Frozen, M1-independent FaceNet encoder with differentiable geometry alignment."""

    def __init__(self, pretrained: str = "casia-webface", input_size: int = 160) -> None:
        super().__init__()
        try:
            from facenet_pytorch import InceptionResnetV1
        except ImportError as error:
            raise RuntimeError(
                "facenet-pytorch is required for M2-Core-1; install the generative extra"
            ) from error
        self.encoder = InceptionResnetV1(pretrained=pretrained, classify=False)
        self.input_size = input_size
        self.encoder.requires_grad_(False)
        self.encoder.eval()

    def train(self, mode: bool = True) -> AuxiliaryFaceEncoder:
        super().train(False)
        self.encoder.eval()
        return self

    def forward(self, canvas: Tensor, affine_theta: Tensor) -> Tensor:
        if canvas.ndim != 4 or canvas.shape[1] != 3:
            raise ValueError("canvas must have shape [B, 3, H, W]")
        if affine_theta.shape != (canvas.shape[0], 2, 3):
            raise ValueError("affine_theta must have shape [B, 2, 3]")
        grid = F.affine_grid(
            affine_theta,
            (canvas.shape[0], 3, self.input_size, self.input_size),
            align_corners=False,
        )
        aligned = F.grid_sample(
            canvas,
            grid,
            mode="bilinear",
            padding_mode="reflection",
            align_corners=False,
        )
        standardized = aligned * (255.0 / 128.0) - (127.5 / 128.0)
        return l2_normalize(self.encoder(standardized))


def parameters_in_millions(modules: Sequence[nn.Module]) -> float:
    return sum(parameter.numel() for module in modules for parameter in module.parameters()) / 1e6
