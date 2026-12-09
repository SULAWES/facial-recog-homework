from __future__ import annotations

from typing import Any

from torch import Tensor

from facial_recog.models.anonymizer.cgan import ConditionalUNetGenerator, compose_inner_face

EVALUATION_PROTOCOL = "all_alphas_path_proxy_v1"


def build_cgan_generator(config: dict[str, Any]) -> ConditionalUNetGenerator:
    model = config["model"]
    return ConditionalUNetGenerator(
        embedding_dim=int(config["aux_identity"]["embedding_dim"]),
        condition_dim=int(model["condition_dim"]),
        base_channels=int(model["generator_base_channels"]),
        au_dim=12 if model["generator"] == "conditional_unet_adain_au" else 0,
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
) -> dict[str, Any] | None:
    if expression_scope == "alpha_decay":
        if expression_weight is None or expression_decay is None:
            raise ValueError("alpha_decay requires its weight and decay settings")
    elif expression_decay is not None:
        raise ValueError("expression_decay requires alpha_decay scope")
    if au_dim == 0 and expression_scope == "all" and evaluation is None:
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
    return contract


def render_cgan(
    generator: ConditionalUNetGenerator,
    batch: dict[str, Tensor],
    condition: Tensor,
    *,
    align_color: bool,
    au_condition: Tensor | None = None,
) -> Tensor:
    """The same conditional forward and final composition in train/Val/inference."""
    arguments = (batch["image"] * (1.0 - batch["mask"]), batch["mask"], batch["contour"], condition)
    if getattr(generator, "au_dim", 0):
        prediction = generator(*arguments, au_condition)
    else:
        prediction = generator(*arguments)
    return compose_inner_face(
        prediction, batch["image"], batch["soft_mask"], align_color=align_color
    )
