from __future__ import annotations

import math
from typing import Any

from torch import Tensor

from facial_recog.models.anonymizer.cgan import (
    ConditionalUNetGenerator,
    StructureRGBBottleneckGenerator,
    compose_inner_face,
)
from facial_recog.models.anonymizer.guidance import guidance_contract
from facial_recog.preprocessing.au_regions import (
    AU_REGION_NAMES,
    AU_REGION_UNITS,
    AU_REGION_VERSION,
)

EVALUATION_PROTOCOL = "all_alphas_path_proxy_v1"
STRUCTURE_RGB_GENERATOR = "conditional_unet_structure_rgb_au"
EXPRESSION_SCALE_GENERATOR = "conditional_unet_expression_scale"
PUSH_BOUNDS = {
    "endpoint": "calibrated_margin_at_alpha_one",
    "continuous_linear": "1-alpha+alpha*calibrated_margin",
    "condition_cosine": "clamp(cosine(source,slerp_condition),0,1)",
}


def uses_spatial_au(config: dict[str, Any]) -> bool:
    return config["model"]["generator"] == "conditional_unet_adain_au_spatial"


def uses_au_condition(config: dict[str, Any]) -> bool:
    return config["model"]["generator"] in {
        "conditional_unet_adain_au", "conditional_unet_adain_au_spatial",
        STRUCTURE_RGB_GENERATOR, EXPRESSION_SCALE_GENERATOR,
    }


def build_cgan_generator(config: dict[str, Any]) -> ConditionalUNetGenerator:
    model = config["model"]
    if model["generator"] == STRUCTURE_RGB_GENERATOR:
        return StructureRGBBottleneckGenerator(
            embedding_dim=int(config["aux_identity"]["embedding_dim"]),
            condition_dim=int(model["condition_dim"]),
            base_channels=int(model["generator_base_channels"]),
            rgb_semantic_channels=int(model["rgb_semantic_channels"]),
        )
    return ConditionalUNetGenerator(
        embedding_dim=int(config["aux_identity"]["embedding_dim"]),
        condition_dim=int(model["condition_dim"]),
        base_channels=int(model["generator_base_channels"]),
        au_dim=12 if uses_au_condition(config) else 0,
        spatial_au=uses_spatial_au(config),
        rgb_input=model.get("rgb_input", "masked_rgb"),
        skip_gate=model.get("skip_gate", "none"),
        expression_scale=model["generator"] == EXPRESSION_SCALE_GENERATOR,
    )


def evaluation_contract(config: dict[str, Any]) -> dict[str, Any] | None:
    if "evaluation" not in config:
        return None
    return {
        "protocol": config["evaluation"]["protocol"],
        "proxy_seed": config["evaluation"]["proxy_seed"],
        "alphas": [float(a) for a in config["output"]["alphas"]],
    }


def conditioning_contract(
    au_dim: int,
    expression_scope: str,
    evaluation: dict[str, Any] | None,
    *,
    expression_weight: float | None = None,
    expression_decay: dict[str, float] | None = None,
    spatial_au: bool = False,
    rgb_input: str = "masked_rgb",
    skip_gate: str = "none",
    rgb_semantic_channels: int | None = None,
    push_mode: str = "endpoint",
    push_weight: float | None = None,
    selection_metric: str = "total",
    guidance: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    if push_mode not in PUSH_BOUNDS:
        raise ValueError("Unsupported push mode")
    if push_mode == "condition_cosine":
        if guidance is None:
            raise ValueError("Condition cosine push requires expression guidance")
        if (isinstance(push_weight, bool) or not isinstance(push_weight, (int, float))
                or not math.isfinite(push_weight) or push_weight <= 0):
            raise ValueError("Condition cosine push requires a finite positive push_weight")
    if selection_metric not in {"total", "non_adv_total"}:
        raise ValueError("Unsupported checkpoint selection metric")
    if rgb_semantic_channels is not None:
        if (
            isinstance(rgb_semantic_channels, bool) or not isinstance(rgb_semantic_channels, int)
            or rgb_semantic_channels <= 0 or rgb_input != "full_rgb" or skip_gate != "none"
            or spatial_au or au_dim != 12
        ):
            raise ValueError("Invalid separated structure/RGB contract")
    if rgb_input not in {"masked_rgb", "full_rgb"}:
        raise ValueError("Unsupported generator RGB input mode")
    if skip_gate not in {"none", "alpha_inner_face"}:
        raise ValueError("Unsupported generator skip gate")
    if skip_gate != "none" and rgb_input != "full_rgb":
        raise ValueError("Inner-face skip gating requires full RGB input")
    if expression_scope == "alpha_decay":
        if expression_weight is None or expression_decay is None:
            raise ValueError("alpha_decay requires its weight and decay settings")
    elif expression_decay is not None:
        raise ValueError("expression_decay requires alpha_decay scope")
    if spatial_au and au_dim != 12:
        raise ValueError("Spatial AU contract requires 12 raw AU values")
    if guidance is not None and (
        au_dim != 12 or spatial_au or rgb_input != "masked_rgb" or evaluation is None
        or expression_scope != "alpha_decay" or selection_metric != "non_adv_total"
    ):
        raise ValueError("Invalid expression guidance contract")
    if (
        au_dim == 0 and expression_scope == "all"
        and evaluation is None and rgb_input == "masked_rgb"
        and push_mode == "endpoint" and selection_metric == "total"
    ):
        return None  # Existing v1-v4 checkpoints retain their original behavior.
    contract = {
        "version": 1,
        "au_input_dim": au_dim,
        "au_input": "detached_original_raw" if au_dim else "none",
        "modulation": "independent_additive_adain" if au_dim else "identity_adain",
        "expression_scope": expression_scope,
        "evaluation": evaluation,
    }
    if expression_scope == "alpha_decay":
        contract["version"] = 2
        contract["expression_loss"] = {
            "schedule": "floor_plus_power_decay",
            "weight_at_zero": float(expression_weight),
            "weight_at_one": float(expression_decay["minimum_weight"]),
            "power": float(expression_decay["power"]),
            "reduction": "per_image_contour_pixels_then_batch_mean",
        }
    if spatial_au:
        contract["version"] = 3
        contract["modulation"] = "identity_global_adain_au_regional"
        contract["spatial_au"] = {
            "geometry": AU_REGION_VERSION,
            "regions": list(AU_REGION_NAMES),
            "au_units": [list(units) for units in AU_REGION_UNITS],
            "encoder": "shared_mlp_with_region_masked_raw_au",
            "projection": "shared_across_regions_per_decoder_layer",
            "injection": "five_decoder_layers_only",
            "overlap": "sum_bounded_by_one",
            "empty_region": "zero_no_fallback",
            "resize": "bilinear_antialias_align_corners_false",
        }
    if rgb_input == "full_rgb":
        contract["version"] = 4
        contract["rgb_input"] = "full_rgb"
    if skip_gate == "alpha_inner_face":
        contract["version"] = 5
        contract["skip_gate"] = {
            "mode": skip_gate,
            "gain": "one_minus_alpha_times_resized_inner_face_mask",
            "layers": "all_four_encoder_decoder_skips",
            "resize": "bilinear_antialias_align_corners_false",
            "deep_encoder": "ungated_full_rgb",
        }
    if rgb_semantic_channels is not None:
        contract["version"] = 6
        contract["encoder_paths"] = {
            "structure": "masked_rgb_mask_contour_four_ungated_skips",
            "rgb": "full_rgb_five_downblocks_bottleneck_only",
            "rgb_base_channels": rgb_semantic_channels,
            "fusion": "concat_then_1x1_before_identity_au_adain",
        }
    if push_mode != "endpoint" or selection_metric != "total":
        contract["version"] = 6
        contract["training_objective"] = {
            "push_mode": push_mode,
            "push_bound": PUSH_BOUNDS[push_mode],
            "push_reduction": ("active_endpoints_mean" if push_mode == "endpoint"
                               else "batch_mean_zero_at_alpha_zero"),
            "selection_metric": selection_metric,
        }
        if push_mode == "condition_cosine":
            contract["training_objective"].update(
                push_weight=float(push_weight), push_active_above=1e-6,
            )
    if guidance is not None:
        contract["version"] = 7
        contract["guidance"] = guidance_contract(guidance)
    return contract


def configured_contract(config: dict[str, Any]) -> dict[str, Any] | None:
    """Use one checkpoint contract for native generation, latency and paired scoring."""
    losses, model = config["losses"], config["model"]
    return conditioning_contract(
        12 if uses_au_condition(config) else 0,
        losses.get("expression_scope", "all"),
        evaluation_contract(config),
        expression_weight=float(losses["expression_weight"]),
        expression_decay=losses.get("expression_decay"),
        spatial_au=uses_spatial_au(config),
        rgb_input=model.get("rgb_input", "masked_rgb"),
        skip_gate=model.get("skip_gate", "none"),
        rgb_semantic_channels=model.get("rgb_semantic_channels"),
        push_mode=losses.get("push_mode", "endpoint"),
        push_weight=losses.get("push_weight"),
        selection_metric=config["training"].get("selection_metric", "total"),
        guidance=config.get("guidance"),
    )


def verify_guided_checkpoint(
    checkpoint: dict[str, Any], experiment: str | None, adversarial_weight: float,
) -> None:
    """Guided trials can share every conditioning tensor but train with different G losses."""
    metadata = checkpoint.get("metadata", {})
    if experiment is not None and metadata.get("experiment") != experiment:
        raise ValueError("Guided checkpoint experiment differs from configuration")
    # The initial guided trials recorded their experiment but not the adversarial weight.
    if "adversarial_weight" in metadata and metadata["adversarial_weight"] != adversarial_weight:
        raise ValueError("Guided checkpoint adversarial weight differs from configuration")


def render_cgan(
    generator: ConditionalUNetGenerator,
    batch: dict[str, Tensor],
    condition: Tensor,
    *,
    align_color: bool,
    au_condition: Tensor | None = None,
    alpha: Tensor | None = None,
) -> Tensor:
    """The same conditional forward and final composition in train/Val/inference."""
    mode = getattr(generator, "rgb_input", "masked_rgb")
    if mode not in {"masked_rgb", "full_rgb"}:
        raise ValueError("Unsupported generator RGB input mode")
    rgb = batch["image"] if mode == "full_rgb" else batch["image"] * (1.0 - batch["mask"])
    arguments = (rgb, batch["mask"], batch["contour"], condition)
    keywords = {"alpha": alpha} if getattr(generator, "skip_gate", "none") != "none" else {}
    if getattr(generator, "expression_scale", False):
        if "emotion" not in batch or "organs" not in batch:
            raise ValueError("Expression scaling requires source emotion and organ maps")
        keywords.update(alpha=alpha, emotion=batch["emotion"], organs=batch["organs"])
    if getattr(generator, "spatial_au", False):
        if "au_regions" not in batch:
            raise ValueError("Spatial AU rendering requires cached-geometry regions")
        prediction = generator(*arguments, au_condition, batch["au_regions"], **keywords)
    elif getattr(generator, "au_dim", 0):
        prediction = generator(*arguments, au_condition, **keywords)
    else:
        prediction = generator(*arguments, **keywords)
    return compose_inner_face(
        prediction, batch["image"], batch["soft_mask"], align_color=align_color
    )
