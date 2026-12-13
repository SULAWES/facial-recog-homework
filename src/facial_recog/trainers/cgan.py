from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from facial_recog.core.utils import write_json
from facial_recog.models.anonymizer.au import LibreFaceAUTeacher
from facial_recog.models.anonymizer.cgan import (
    AuxiliaryFaceEncoder,
    ConditionalUNetGenerator,
    PatchDiscriminator,
    apply_adaptive_augmentation,
    compose_inner_face,
    expression_gradient_loss,
    expression_gradient_per_sample,
    sample_alpha,
    select_path_proxy_embeddings,
    select_proxy_embeddings,
    spherical_interpolate,
)
from facial_recog.models.anonymizer.guidance import ExpressionGuidance
from facial_recog.models.anonymizer.protocol import (
    EVALUATION_PROTOCOL,
    conditioning_contract,
    render_cgan,
    verify_guided_checkpoint,
)
from facial_recog.trainers.cgan_diagnostics import EpochDiagnosticGate

ADA_STATISTIC_DEFINITION = "image_mean_real_logit_sign"
ADA_STATE_VERSION = 2


def ada_real_signs(real_logits: Tensor) -> Tensor:
    """Return one StyleGAN2-ADA real-logit sign per image.

    PatchGAN emits a spatial logit map, whereas the original ADA discriminator emits
    one scalar per image. Reduce each map to an image-level score before taking its
    sign so the configured target remains on the documented [-1, 1] scale.
    """
    if real_logits.ndim == 0 or real_logits.shape[0] == 0:
        raise ValueError("real_logits must contain a non-empty batch")
    image_logits = real_logits.detach().float().reshape(real_logits.shape[0], -1).mean(dim=1)
    return image_logits.sign()


def masked_reconstruction_per_sample(
    prediction: Tensor,
    target: Tensor,
    mask: Tensor,
    *,
    epsilon: float = 1e-6,
) -> Tensor:
    """Return per-image L1 normalized by valid soft-mask pixels and RGB channels."""
    if prediction.shape != target.shape:
        raise ValueError("Prediction and target must have identical shapes")
    if mask.ndim != 4 or mask.shape[0] != prediction.shape[0] or mask.shape[1] != 1:
        raise ValueError("Reconstruction mask must have shape Nx1xHxW")
    if mask.shape[2:] != prediction.shape[2:]:
        raise ValueError("Reconstruction mask spatial size must match the images")
    weighted_error = (prediction - target).abs() * mask
    denominator = mask.sum(dim=(1, 2, 3)) * prediction.shape[1]
    return weighted_error.sum(dim=(1, 2, 3)) / denominator.clamp_min(epsilon)


class ConditionalGANTrainer:
    """Hinge-GAN loop whose identity and utility losses see the final composite image."""

    def __init__(
        self,
        generator: ConditionalUNetGenerator,
        discriminator: PatchDiscriminator,
        auxiliary_encoder: AuxiliaryFaceEncoder,
        prototypes: Tensor,
        *,
        proxy_maximum_similarity: float,
        push_margin: float,
        generator_optimizer: torch.optim.Optimizer,
        discriminator_optimizer: torch.optim.Optimizer,
        generator_scheduler: Any,
        discriminator_scheduler: Any,
        device: torch.device,
        checkpoint_dir: str | Path,
        amp_dtype: torch.dtype,
        alpha_zero_probability: float,
        alpha_one_probability: float,
        adversarial_weight: float,
        identity_weight: float,
        expression_weight: float,
        reconstruction_weight: float,
        push_weight: float,
        align_color: bool,
        gradient_clip_norm: float,
        ada_initial_probability: float,
        ada_maximum_probability: float,
        ada_target: float,
        ada_interval: int,
        ada_speed_kimg: float,
        ada_brightness: float,
        ada_contrast: float,
        au_teacher: LibreFaceAUTeacher | None = None,
        au_weight: float = 0.0,
        expression_scope: str = "all",
        expression_decay: dict[str, float] | None = None,
        evaluation: dict[str, Any] | None = None,
        push_mode: str = "endpoint",
        selection_metric: str = "total",
        diagnostic_gate: EpochDiagnosticGate | None = None,
        guidance: ExpressionGuidance | None = None,
    ) -> None:
        if not math.isfinite(au_weight) or au_weight < 0:
            raise ValueError("AU weight must be finite and non-negative")
        if (au_teacher is None) != (au_weight == 0):
            raise ValueError("A positive AU weight and an AU teacher must be supplied together")
        if expression_scope not in {"all", "alpha_zero", "alpha_decay"}:
            raise ValueError("Unsupported expression_scope")
        if expression_scope == "alpha_decay":
            if expression_decay is None or set(expression_decay) != {"minimum_weight", "power"}:
                raise ValueError("alpha_decay requires minimum_weight and power")
            minimum, power = expression_decay["minimum_weight"], expression_decay["power"]
            if any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                for v in (expression_weight, minimum, power)
            ):
                raise ValueError("Expression decay settings must be finite numbers")
            if not 0 <= minimum <= expression_weight or expression_weight <= 0 or power < 1:
                raise ValueError("Expression decay requires 0 <= minimum <= weight and power >= 1")
        elif expression_decay is not None:
            raise ValueError("expression_decay requires alpha_decay scope")
        if getattr(generator, "au_dim", 0) and au_teacher is None:
            raise ValueError("AU-conditioned generator requires an AU teacher")
        if getattr(generator, "au_dim", 0) and evaluation is None:
            raise ValueError("AU-conditioned generator requires the shared evaluation protocol")
        if getattr(generator, "rgb_input", "masked_rgb") == "full_rgb" and evaluation is None:
            raise ValueError("Full RGB input requires the shared evaluation protocol")
        if evaluation is not None and evaluation.get("protocol") != EVALUATION_PROTOCOL:
            raise ValueError("Unsupported cGAN evaluation protocol")
        self.expression_scope = expression_scope
        self.expression_decay = None if expression_decay is None else dict(expression_decay)
        self.evaluation = evaluation
        if selection_metric not in {"total", "non_adv_total"}:
            raise ValueError("Unsupported checkpoint selection metric")
        if push_mode == "continuous_linear" and not -1 <= push_margin < 1:
            raise ValueError("Continuous push requires a finite calibrated margin below one")
        self.push_mode = push_mode
        self.selection_metric = selection_metric
        self.diagnostic_gate = diagnostic_gate
        if getattr(generator, "expression_scale", False) != (guidance is not None):
            raise ValueError("Expression-scale generator and guidance must be supplied together")
        if guidance is not None and guidance.glint is None:
            raise ValueError("Training guidance requires the Glint teacher")
        self.guidance = None if guidance is None else guidance.to(device).eval()
        self.conditioning = conditioning_contract(
            getattr(generator, "au_dim", 0),
            expression_scope,
            evaluation,
            expression_weight=expression_weight,
            expression_decay=self.expression_decay,
            spatial_au=getattr(generator, "spatial_au", False),
            rgb_input=getattr(generator, "rgb_input", "masked_rgb"),
            skip_gate=getattr(generator, "skip_gate", "none"),
            rgb_semantic_channels=getattr(generator, "rgb_semantic_channels", None),
            push_mode=push_mode,
            push_weight=push_weight,
            selection_metric=selection_metric,
            guidance=None if guidance is None else guidance.settings,
        )
        self.generator = generator.to(device)
        self.discriminator = discriminator.to(device)
        self.auxiliary_encoder = auxiliary_encoder.to(device).eval()
        self.au_teacher = None if au_teacher is None else au_teacher.to(device).eval()
        if self.au_teacher is not None:
            self.au_teacher.requires_grad_(False)
        self.au_supervision = (
            None if au_teacher is None else {**au_teacher.metadata, "weight": au_weight}
        )
        self.prototypes = prototypes.to(device)
        self.proxy_maximum_similarity = proxy_maximum_similarity
        self.push_margin = push_margin
        self.generator_optimizer = generator_optimizer
        self.discriminator_optimizer = discriminator_optimizer
        self.generator_scheduler = generator_scheduler
        self.discriminator_scheduler = discriminator_scheduler
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.use_amp = device.type == "cuda"
        self.amp_dtype = amp_dtype
        self.alpha_zero_probability = alpha_zero_probability
        self.alpha_one_probability = alpha_one_probability
        self.loss_weights = {
            "adversarial": adversarial_weight,
            "identity": identity_weight,
            "expression": expression_weight,
            "reconstruction": reconstruction_weight,
            "push": push_weight,
            "au": au_weight,
        }
        self.align_color = align_color
        self.gradient_clip_norm = gradient_clip_norm
        self.ada_probability = ada_initial_probability
        self.ada_maximum_probability = ada_maximum_probability
        self.ada_target = ada_target
        self.ada_interval = ada_interval
        self.ada_speed_kimg = ada_speed_kimg
        self.ada_brightness = ada_brightness
        self.ada_contrast = ada_contrast
        self.ada_sign_sum = torch.zeros((), device=device, dtype=torch.float32)
        self.ada_sign_count = 0
        self.ada_last_statistic: float | None = None
        self.global_step = 0
        self.start_epoch = 1
        self.best_validation_loss = float("inf")
        self.history: list[dict[str, object]] = []

    @staticmethod
    def _set_requires_grad(module: nn.Module, enabled: bool) -> None:
        for parameter in module.parameters():
            parameter.requires_grad_(enabled)

    def _move_batch(self, batch: dict[str, Tensor | list[str]]) -> dict[str, Tensor]:
        return {
            key: value.to(self.device, non_blocking=True)
            for key, value in batch.items()
            if isinstance(value, Tensor)
        }

    def _augment(self, images: Tensor) -> Tensor:
        return apply_adaptive_augmentation(
            images,
            self.ada_probability,
            brightness=self.ada_brightness,
            contrast=self.ada_contrast,
        )

    def _generator_losses(
        self,
        final: Tensor,
        original: Tensor,
        reconstruction_mask: Tensor,
        contour: Tensor,
        theta: Tensor,
        original_embedding: Tensor,
        condition: Tensor,
        alpha: Tensor,
        *,
        augment_adversarial: bool,
        au_quad: Tensor | None = None,
        au_target: Tensor | None = None,
        guidance_batch: dict[str, Tensor] | None = None,
    ) -> dict[str, Tensor]:
        discriminator_input = self._augment(final) if augment_adversarial else final
        adversarial = -self.discriminator(discriminator_input).mean()
        generated_embedding = self.auxiliary_encoder(final, theta)
        identity = (1.0 - F.cosine_similarity(generated_embedding, condition)).mean()
        source_similarity = F.cosine_similarity(generated_embedding, original_embedding)
        full_anonymous = alpha >= 1.0 - 1e-6
        push_metrics = {}
        if self.push_mode in {"continuous_linear", "condition_cosine"}:
            if alpha.shape != source_similarity.shape or not torch.isfinite(alpha).all():
                raise ValueError("Continuous push requires finite alpha shaped [B]")
            if ((alpha < 0) | (alpha > 1)).any():
                raise ValueError("Continuous push requires alpha in [0, 1]")
            if self.push_mode == "condition_cosine":
                # Enforce the actual requested angular displacement. Once the target
                # is orthogonal, do not ask G to manufacture negative similarity.
                upper = F.cosine_similarity(
                    original_embedding.detach().float(), condition.detach().float(),
                ).clamp(0.0, 1.0)
                active = alpha > 1e-6
            else:
                upper = 1.0 - alpha.float() * (1.0 - self.push_margin)
                active = alpha > 0
            excess = F.relu(source_similarity.float() - upper)
            push = torch.where(active, excess, torch.zeros_like(excess)).mean()
            push_metrics = {
                "push_upper_bound": upper.mean(),
                "push_violation_fraction": (active & (excess > 0)).float().mean(),
            }
        elif bool(full_anonymous.any()):
            push = F.relu(source_similarity[full_anonymous] - self.push_margin).mean()
        else:
            push = final.new_zeros(())
        self_reconstruction = alpha <= 1e-6
        expression_metrics = {}
        if self.expression_scope == "alpha_decay":
            per_sample = expression_gradient_per_sample(final, original, contour)
            if alpha.shape != per_sample.shape:
                raise ValueError("Expression decay requires one alpha per image")
            minimum = self.expression_decay["minimum_weight"]
            weights = minimum + (self.loss_weights["expression"] - minimum) * (
                1.0 - alpha.float()
            ).pow(self.expression_decay["power"])
            expression = per_sample.mean()
            weighted_per_sample = weights * per_sample
            expression_weighted = weighted_per_sample.mean()
            expression_metrics = {
                "expression_weight_mean": weights.mean(),
                "expression_zero_fraction": self_reconstruction.float().mean(),
                "expression_zero_weighted": (weighted_per_sample * self_reconstruction).mean(),
            }
        elif self.expression_scope == "all":
            expression = expression_gradient_loss(final, original, contour)
        elif bool(self_reconstruction.any()):
            expression = expression_gradient_loss(
                final[self_reconstruction],
                original[self_reconstruction],
                contour[self_reconstruction],
            )
        else:
            expression = final.new_zeros(())
        if self.expression_scope != "alpha_decay":
            expression_weighted = self.loss_weights["expression"] * expression
        reconstruction_per_sample = masked_reconstruction_per_sample(
            final,
            original,
            reconstruction_mask,
        )
        if bool(self_reconstruction.any()):
            reconstruction = reconstruction_per_sample[self_reconstruction].mean()
        else:
            reconstruction = final.new_zeros(())
        au = self._au_loss(final, original, au_quad, au_target)
        au_weighted = self.loss_weights["au"] * au
        total = (
            self.loss_weights["adversarial"] * adversarial
            + self.loss_weights["identity"] * identity
            + expression_weighted
            + self.loss_weights["reconstruction"] * reconstruction
            + self.loss_weights["push"] * push
            + au_weighted
        )
        non_adv_total = (
            self.loss_weights["identity"] * identity
            + expression_weighted
            + self.loss_weights["reconstruction"] * reconstruction
            + self.loss_weights["push"] * push
            + au_weighted
        )
        guidance_metrics = {}
        if self.guidance is not None:
            if guidance_batch is None:
                raise ValueError("Missing source batch for expression guidance")
            guidance_metrics = self.guidance.losses(final, guidance_batch, alpha)
            total = total + guidance_metrics["guidance_weighted"]
            non_adv_total = non_adv_total + guidance_metrics["guidance_weighted"]
        return {
            "total": total,
            "non_adv_total": non_adv_total,
            "adversarial": adversarial,
            "identity": identity,
            "expression": expression,
            "expression_weighted": expression_weighted,
            **expression_metrics,
            "reconstruction": reconstruction,
            "push": push,
            **push_metrics,
            "au": au,
            "au_weighted": au_weighted,
            "target_cosine": 1.0 - identity,
            "source_cosine": source_similarity.mean(),
            **guidance_metrics,
        }

    @torch.no_grad()
    def _au_target(self, batch: dict[str, Tensor]) -> Tensor | None:
        if self.au_teacher is None:
            return None
        return self.au_teacher(batch["image"], batch["au_quad"])

    def _prepare_targets(self, batch: dict[str, Tensor]) -> Tensor | None:
        if self.guidance is not None:
            self.guidance.prepare(batch)
        return self._au_target(batch)

    def _au_loss(
        self,
        final: Tensor,
        original: Tensor,
        quad: Tensor | None,
        target: Tensor | None = None,
    ) -> Tensor:
        if self.au_teacher is None:
            return final.new_zeros((), dtype=torch.float32)
        if quad is None:
            raise ValueError("AU supervision requires original-image au_quad geometry")
        # Freeze only target computation. The generated branch needs input gradients.
        if target is None:
            with torch.no_grad():
                target = self.au_teacher(original, quad)
        if target.requires_grad:
            raise ValueError("AU target/condition must be detached")
        prediction = self.au_teacher(final, quad)
        return F.l1_loss(prediction, target)

    def _update_ada(self, real_logits: Tensor) -> None:
        if self.ada_interval <= 0:
            return
        signs = ada_real_signs(real_logits)
        self.ada_sign_sum.add_(signs.sum())
        self.ada_sign_count += signs.numel()
        if self.global_step % self.ada_interval != 0:
            return
        real_sign = float((self.ada_sign_sum / self.ada_sign_count).item())
        if math.isclose(real_sign, self.ada_target, rel_tol=0.0, abs_tol=1e-6):
            direction = 0.0
        else:
            direction = 1.0 if real_sign > self.ada_target else -1.0
        adjustment = direction * (self.ada_sign_count / (self.ada_speed_kimg * 1000.0))
        self.ada_probability = min(
            self.ada_maximum_probability,
            max(0.0, self.ada_probability + adjustment),
        )
        self.ada_last_statistic = real_sign
        self.ada_sign_sum.zero_()
        self.ada_sign_count = 0

    def run_train_epoch(self, loader: DataLoader) -> dict[str, float]:
        self.generator.train()
        self.discriminator.train()
        self.auxiliary_encoder.eval()
        if self.au_teacher is not None:
            self.au_teacher.eval()
        sums: dict[str, float] = {}
        samples = 0
        started = time.perf_counter()
        total_steps = len(loader)
        for step, raw_batch in enumerate(loader, start=1):
            batch = self._move_batch(raw_batch)
            original = batch["image"]
            soft_mask = batch["soft_mask"]
            contour = batch["contour"]
            theta = batch["aux_theta"]
            batch_size = original.shape[0]
            with (
                torch.no_grad(),
                torch.amp.autocast(
                    device_type=self.device.type,
                    dtype=self.amp_dtype,
                    enabled=self.use_amp,
                ),
            ):
                original_embedding = self.auxiliary_encoder(original, theta)
                proxy = select_proxy_embeddings(
                    original_embedding,
                    self.prototypes,
                    self.proxy_maximum_similarity,
                    random=True,
                )
                alpha = sample_alpha(
                    batch_size,
                    zero_probability=self.alpha_zero_probability,
                    one_probability=self.alpha_one_probability,
                    device=self.device,
                )
                condition = spherical_interpolate(original_embedding, proxy, alpha)
                au_target = self._prepare_targets(batch)
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.use_amp,
            ):
                final = render_cgan(
                    self.generator,
                    batch,
                    condition,
                    align_color=self.align_color,
                    au_condition=au_target,
                    alpha=alpha,
                )

            self._set_requires_grad(self.discriminator, True)
            self.discriminator_optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.use_amp,
            ):
                real_logits = self.discriminator(self._augment(original))
                fake_logits = self.discriminator(self._augment(final.detach()))
                discriminator_loss = (
                    F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits).mean()
                )
            if not torch.isfinite(discriminator_loss):
                raise FloatingPointError("Non-finite discriminator loss")
            discriminator_loss.backward()
            nn.utils.clip_grad_norm_(self.discriminator.parameters(), self.gradient_clip_norm)
            self.discriminator_optimizer.step()

            self._set_requires_grad(self.discriminator, False)
            self.generator_optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.use_amp,
            ):
                losses = self._generator_losses(
                    final,
                    original,
                    soft_mask,
                    contour,
                    theta,
                    original_embedding,
                    condition,
                    alpha,
                    augment_adversarial=True,
                    au_quad=batch.get("au_quad"),
                    au_target=au_target,
                    guidance_batch=batch,
                )
            if not torch.isfinite(losses["total"]):
                raise FloatingPointError("Non-finite generator loss")
            losses["total"].backward()
            nn.utils.clip_grad_norm_(self.generator.parameters(), self.gradient_clip_norm)
            self.generator_optimizer.step()
            self._set_requires_grad(self.discriminator, True)

            self.global_step += 1
            self._update_ada(real_logits)
            metrics = {
                "discriminator": discriminator_loss,
                **losses,
                "alpha_mean": alpha.mean(),
            }
            for name, value in metrics.items():
                sums[name] = sums.get(name, 0.0) + float(value.detach()) * batch_size
            samples += batch_size
            if step % 100 == 0 or step == total_steps:
                elapsed = time.perf_counter() - started
                print(
                    f"train_step={step}/{total_steps} "
                    f"g={sums['total'] / samples:.4f} "
                    f"d={sums['discriminator'] / samples:.4f} "
                    f"samples_per_second={samples / elapsed:.1f}"
                )
        result = {
            **{name: value / samples for name, value in sums.items()},
            "samples": float(samples),
            "seconds": time.perf_counter() - started,
            "ada_probability": self.ada_probability,
        }
        if self.ada_last_statistic is not None:
            result["ada_real_sign"] = self.ada_last_statistic
        return result

    @torch.inference_mode()
    def run_validation(self, loader: DataLoader) -> dict[str, Any]:
        self.generator.eval()
        self.discriminator.eval()
        self.auxiliary_encoder.eval()
        if self.au_teacher is not None:
            self.au_teacher.eval()
        if self.evaluation is not None:
            return self._run_paired_validation(loader)
        sums: dict[str, float] = {}
        samples = 0
        started = time.perf_counter()
        alpha_values = (0.0, 0.5, 1.0)
        for raw_batch in loader:
            batch = self._move_batch(raw_batch)
            original = batch["image"]
            mask = batch["mask"]
            soft_mask = batch["soft_mask"]
            contour = batch["contour"]
            theta = batch["aux_theta"]
            batch_size = original.shape[0]
            alpha = original.new_tensor(
                [alpha_values[(samples + index) % len(alpha_values)] for index in range(batch_size)]
            )
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.use_amp,
            ):
                original_embedding = self.auxiliary_encoder(original, theta)
                proxy = select_proxy_embeddings(
                    original_embedding,
                    self.prototypes,
                    self.proxy_maximum_similarity,
                    random=False,
                )
                condition = spherical_interpolate(original_embedding, proxy, alpha)
                prediction = self.generator(
                    original * (1.0 - mask),
                    mask,
                    contour,
                    condition,
                )
                final = compose_inner_face(
                    prediction,
                    original,
                    soft_mask,
                    align_color=self.align_color,
                )
                losses = self._generator_losses(
                    final,
                    original,
                    soft_mask,
                    contour,
                    theta,
                    original_embedding,
                    condition,
                    alpha,
                    augment_adversarial=False,
                    au_quad=batch.get("au_quad"),
                )
            for name, value in losses.items():
                sums[name] = sums.get(name, 0.0) + float(value) * batch_size
            samples += batch_size
        return {
            **{name: value / samples for name, value in sums.items()},
            "samples": float(samples),
            "seconds": time.perf_counter() - started,
        }

    @torch.inference_mode()
    def _run_paired_validation(self, loader: DataLoader) -> dict[str, Any]:
        started = time.perf_counter()
        levels = self.evaluation["alphas"]
        sums: dict[str, dict[str, float]] = {str(a): {} for a in levels}
        source_samples = 0
        for raw_batch in loader:
            batch = self._move_batch(raw_batch)
            original = batch["image"]
            count = len(original)
            with torch.amp.autocast(
                device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
            ):
                source = self.auxiliary_encoder(original, batch["aux_theta"])
                proxy = select_path_proxy_embeddings(
                    source,
                    self.prototypes,
                    self.proxy_maximum_similarity,
                    raw_batch["path"],
                    self.evaluation["proxy_seed"],
                )
                au_target = self._prepare_targets(batch)
                for level in levels:
                    alpha = original.new_full((count,), level)
                    condition = spherical_interpolate(source, proxy, alpha)
                    final = render_cgan(
                        self.generator,
                        batch,
                        condition,
                        align_color=self.align_color,
                        au_condition=au_target,
                        alpha=alpha,
                    )
                    losses = self._generator_losses(
                        final,
                        original,
                        batch["soft_mask"],
                        batch["contour"],
                        batch["aux_theta"],
                        source,
                        condition,
                        alpha,
                        augment_adversarial=False,
                        au_quad=batch.get("au_quad"),
                        au_target=au_target,
                        guidance_batch=batch,
                    )
                    for name, value in losses.items():
                        sums[str(level)][name] = (
                            sums[str(level)].get(name, 0.0) + float(value) * count
                        )
            source_samples += count
        by_alpha = {
            key: {
                **{name: value / source_samples for name, value in values.items()},
                "samples": source_samples,
            }
            for key, values in sums.items()
        }
        mean = {
            name: sum(values[name] for values in by_alpha.values()) / len(levels)
            for name in next(iter(sums.values()))
        }
        return {
            **mean,
            "source_samples": source_samples,
            "samples": source_samples * len(levels),
            "by_alpha": by_alpha,
            "seconds": time.perf_counter() - started,
        }

    def _checkpoint_state(self, epoch: int, metadata: dict[str, Any]) -> dict[str, Any]:
        if self.guidance is not None:
            metadata = {**metadata, "adversarial_weight": self.loss_weights["adversarial"]}
        return {
            "epoch": epoch,
            "generator": self.generator.state_dict(),
            "discriminator": self.discriminator.state_dict(),
            "generator_optimizer": self.generator_optimizer.state_dict(),
            "discriminator_optimizer": self.discriminator_optimizer.state_dict(),
            "generator_scheduler": self.generator_scheduler.state_dict(),
            "discriminator_scheduler": self.discriminator_scheduler.state_dict(),
            "best_validation_loss": self.best_validation_loss,
            "ada_probability": self.ada_probability,
            "ada_statistic_definition": ADA_STATISTIC_DEFINITION,
            "ada_state_version": ADA_STATE_VERSION,
            "ada_sign_sum": float(self.ada_sign_sum.item()),
            "ada_sign_count": self.ada_sign_count,
            "ada_last_statistic": self.ada_last_statistic,
            "global_step": self.global_step,
            "au_supervision": self.au_supervision,
            "conditioning_contract": self.conditioning,
            "selection_metric": self.selection_metric,
            "diagnostic_gate": self.diagnostic_gate.contract if self.diagnostic_gate else None,
            "metadata": metadata,
        }

    @torch.inference_mode()
    def save_preview(self, loader: DataLoader, epoch: int, count: int = 6) -> None:
        self.generator.eval()
        raw_batch = next(iter(loader))
        if self.evaluation is not None:
            self._save_paired_preview(raw_batch, epoch, count)
            return
        batch = self._move_batch(raw_batch)
        original = batch["image"][:count]
        mask = batch["mask"][:count]
        soft_mask = batch["soft_mask"][:count]
        contour = batch["contour"][:count]
        theta = batch["aux_theta"][:count]
        alpha = torch.linspace(0.0, 1.0, len(original), device=self.device)
        with torch.amp.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
            enabled=self.use_amp,
        ):
            original_embedding = self.auxiliary_encoder(original, theta)
            proxy = select_proxy_embeddings(
                original_embedding,
                self.prototypes,
                self.proxy_maximum_similarity,
                random=False,
            )
            condition = spherical_interpolate(original_embedding, proxy, alpha)
            prediction = self.generator(
                original * (1.0 - mask),
                mask,
                contour,
                condition,
            )
            final = compose_inner_face(
                prediction,
                original,
                soft_mask,
                align_color=self.align_color,
            )
        preview_dir = self.checkpoint_dir / "previews"
        preview_dir.mkdir(parents=True, exist_ok=True)
        save_image(
            torch.cat((original, final), dim=0).float(),
            preview_dir / f"epoch_{epoch:03d}.png",
            nrow=len(original),
        )

    @torch.inference_mode()
    def _save_paired_preview(self, raw_batch: dict, epoch: int, count: int) -> None:
        batch = {k: v[:count] for k, v in self._move_batch(raw_batch).items()}
        original = batch["image"]
        rows = [original]
        with torch.amp.autocast(
            device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
        ):
            source = self.auxiliary_encoder(original, batch["aux_theta"])
            proxy = select_path_proxy_embeddings(
                source,
                self.prototypes,
                self.proxy_maximum_similarity,
                raw_batch["path"][:count],
                self.evaluation["proxy_seed"],
            )
            au_target = self._prepare_targets(batch)
            for level in self.evaluation["alphas"]:
                alpha = original.new_full((len(original),), level)
                condition = spherical_interpolate(source, proxy, alpha)
                rows.append(
                    render_cgan(
                        self.generator,
                        batch,
                        condition,
                        align_color=self.align_color,
                        au_condition=au_target,
                        alpha=alpha,
                    )
                )
        directory = self.checkpoint_dir / "previews"
        directory.mkdir(parents=True, exist_ok=True)
        save_image(
            torch.cat(rows).float(), directory / f"epoch_{epoch:03d}.png", nrow=len(original)
        )

    def resume(self, path: str | Path, *, experiment: str | None = None) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        statistic_definition = checkpoint.get("ada_statistic_definition")
        state_version = checkpoint.get("ada_state_version")
        if statistic_definition != ADA_STATISTIC_DEFINITION or state_version != ADA_STATE_VERSION:
            raise ValueError(
                "Checkpoint uses the legacy ADA positive-rate statistic; restart training "
                "with the corrected signed statistic instead of resuming it"
            )
        if checkpoint.get("au_supervision") != self.au_supervision:
            raise ValueError("Checkpoint AU supervision differs; start a separate experiment")
        if checkpoint.get("conditioning_contract") != self.conditioning:
            raise ValueError(
                "Checkpoint conditioning/evaluation differs; start a separate experiment"
            )
        if checkpoint.get("selection_metric", "total") != self.selection_metric:
            raise ValueError("Checkpoint selection metric differs")
        if self.guidance is not None:
            verify_guided_checkpoint(checkpoint, experiment, self.loss_weights["adversarial"])
        gate_contract = self.diagnostic_gate.contract if self.diagnostic_gate else None
        if checkpoint.get("diagnostic_gate") != gate_contract:
            raise ValueError("Checkpoint diagnostic gate differs")
        self.generator.load_state_dict(checkpoint["generator"])
        self.discriminator.load_state_dict(checkpoint["discriminator"])
        self.generator_optimizer.load_state_dict(checkpoint["generator_optimizer"])
        self.discriminator_optimizer.load_state_dict(checkpoint["discriminator_optimizer"])
        self.generator_scheduler.load_state_dict(checkpoint["generator_scheduler"])
        self.discriminator_scheduler.load_state_dict(checkpoint["discriminator_scheduler"])
        self.start_epoch = int(checkpoint["epoch"]) + 1
        self.best_validation_loss = float(checkpoint["best_validation_loss"])
        self.ada_probability = float(checkpoint["ada_probability"])
        self.ada_sign_sum.fill_(float(checkpoint["ada_sign_sum"]))
        self.ada_sign_count = int(checkpoint["ada_sign_count"])
        value = checkpoint["ada_last_statistic"]
        self.ada_last_statistic = None if value is None else float(value)
        self.global_step = int(checkpoint["global_step"])
        history_path = Path(path).with_name("history.json")
        if history_path.is_file():
            self.history = json.loads(history_path.read_text(encoding="utf-8"))
        print(
            f"resumed={path} next_epoch={self.start_epoch} "
            f"best_validation_loss={self.best_validation_loss:.5f}"
        )

    def fit(
        self,
        train_loader: DataLoader,
        validation_loader: DataLoader,
        epochs: int,
        *,
        metadata: dict[str, Any],
    ) -> list[dict[str, object]]:
        if self.start_epoch > epochs:
            raise ValueError("Checkpoint epoch is already beyond the requested target")
        if self.diagnostic_gate and self.start_epoch > self.diagnostic_gate.epoch:
            self.diagnostic_gate.require_pass(self.history)
        for epoch in range(self.start_epoch, epochs + 1):
            train_metrics = self.run_train_epoch(train_loader)
            validation_metrics = self.run_validation(validation_loader)
            self.save_preview(validation_loader, epoch)
            self.generator_scheduler.step()
            self.discriminator_scheduler.step()
            validation_loss = validation_metrics[self.selection_metric]
            is_best = validation_loss < self.best_validation_loss
            if is_best:
                self.best_validation_loss = validation_loss
            record: dict[str, object] = {
                "epoch": epoch,
                "train": train_metrics,
                "validation": validation_metrics,
                "best_validation_loss": self.best_validation_loss,
                "selection_metric": self.selection_metric,
                "selection_value": validation_loss,
            }
            self.history.append(record)
            state = self._checkpoint_state(epoch, metadata)
            if is_best:
                torch.save(state, self.checkpoint_dir / "best.pt")
            torch.save(state, self.checkpoint_dir / "last.pt")
            write_json(self.checkpoint_dir / "history.json", self.history)
            ada_statistic = (
                f" ada_stat={train_metrics['ada_real_sign']:.4f}"
                if "ada_real_sign" in train_metrics
                else ""
            )
            print(
                f"epoch={epoch}/{epochs} "
                f"g={train_metrics['total']:.4f} d={train_metrics['discriminator']:.4f} "
                f"id={train_metrics['identity']:.4f} expr={train_metrics['expression']:.4f} "
                f"rec={train_metrics['reconstruction']:.4f} "
                f"au={train_metrics['au']:.4f} au_weighted={train_metrics['au_weighted']:.4f} "
                f"val={validation_metrics['total']:.4f} "
                f"selection={self.selection_metric}:{validation_loss:.4f} "
                f"target_cos={validation_metrics['target_cosine']:.4f} "
                f"ada={self.ada_probability:.4f}{ada_statistic}"
            )
            if "by_alpha" in validation_metrics:
                print(
                    "val_by_alpha="
                    + json.dumps(
                        {
                            alpha: {name: values[name] for name in (
                                "total", "non_adv_total", "au", "source_cosine", "target_cosine",
                            )}
                            for alpha, values in validation_metrics["by_alpha"].items()
                        }
                    )
                )
            if self.diagnostic_gate and epoch == self.diagnostic_gate.epoch:
                torch.save(state, self.checkpoint_dir / f"diagnostic_epoch_{epoch:03d}.pt")
                report = self.diagnostic_gate.save_report(self.history, self.checkpoint_dir)
                print("DIAGNOSTIC_GATE_PAUSED=" + json.dumps(report), flush=True)
                break  # Always report first; only an explicit, passing resume may proceed.
        return self.history
