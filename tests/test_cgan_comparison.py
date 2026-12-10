import importlib.util
from pathlib import Path

import numpy as np
import pytest

from facial_recog.core.config import load_runtime_config

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "paired_cgan_eval", ROOT / "scripts/eval/compare_cgan_v4_v5.py"
)
PAIRED = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PAIRED)


def test_two_checkpoint_au_report_keeps_legacy_format():
    arrays = {
        "best_cgan_alpha1_error": np.ones((3, 12)),
        "last_cgan_alpha1_error": np.full((3, 12), 0.5),
    }
    report = PAIRED.au_comparisons(arrays, {"best": None, "last": None}, [1.0])
    assert set(report) == {"cgan_alpha1"}
    assert report["cgan_alpha1"]["relative_mae_reduction"] == pytest.approx(0.5)
    assert report["cgan_alpha1"]["mean_paired_mae_delta"] == pytest.approx(-0.5)


def test_four_checkpoint_au_report_does_not_mix_baselines():
    scales = {"v5_best": 1.0, "v5_last": 2.0, "v6_best": 0.75, "v6_last": 0.5}
    arrays = {
        f"{label}_cgan_alpha1_error": np.full((3, 12), scale) for label, scale in scales.items()
    }
    report = PAIRED.au_comparisons(arrays, scales, [1.0])
    assert len(report) == 6
    assert report["v5_best_vs_v6_best"]["cgan_alpha1"]["relative_mae_reduction"] == pytest.approx(
        0.25
    )
    assert report["v5_last_vs_v6_last"]["cgan_alpha1"]["relative_mae_reduction"] == pytest.approx(
        0.75
    )
    assert report["v6_best_vs_v6_last"]["cgan_alpha1"]["samples_with_lower_mae_rate"] == 1.0
    arrays["v6_last_cgan_alpha1_error"] = np.ones((2, 12))
    with pytest.raises(ValueError, match="shapes differ"):
        PAIRED.au_comparisons(arrays, scales, [1.0])


def test_paired_evaluation_uses_v6_decay_contract_and_preserves_v5():
    v5 = load_runtime_config(ROOT / PAIRED.CONFIGS["v5"], "cgan")
    v6 = load_runtime_config(ROOT / PAIRED.CONFIGS["v6"], "cgan")
    assert PAIRED.model_contract(v5)["version"] == 1
    contract = PAIRED.model_contract(v6)
    assert contract["version"] == 2
    assert contract["expression_loss"] == {
        "schedule": "floor_plus_power_decay",
        "weight_at_zero": 12.0,
        "weight_at_one": 3.0,
        "power": 2.0,
        "reduction": "per_image_contour_pixels_then_batch_mean",
    }


def test_spatial_comparison_preserves_raw_au_and_contour_contract():
    configs = {v: load_runtime_config(ROOT / PAIRED.CONFIGS[v], "cgan") for v in ("v6", "v7")}
    PAIRED.verify_training_setup(configs)
    previous = PAIRED.model_contract(configs["v6"])
    spatial = PAIRED.model_contract(configs["v7"])
    assert spatial["version"] == 3
    assert spatial["au_input_dim"] == 12
    assert spatial["au_input"] == "detached_original_raw"
    assert spatial["modulation"] == "identity_global_adain_au_regional"
    assert spatial["spatial_au"]["injection"] == "five_decoder_layers_only"
    assert spatial["expression_loss"] == previous["expression_loss"]
    assert spatial["evaluation"] == previous["evaluation"]


@pytest.mark.parametrize("section,key,value", [
    ("model", "generator_base_channels", 64),
    ("losses", "au_weight", 9.0),
    ("evaluation", "proxy_seed", 999),
])
def test_spatial_comparison_rejects_uncontrolled_changes(section, key, value):
    configs = {v: load_runtime_config(ROOT / PAIRED.CONFIGS[v], "cgan") for v in ("v6", "v7")}
    configs["v7"][section][key] = value
    with pytest.raises(ValueError, match="change|differs"):
        PAIRED.verify_training_setup(configs)


def test_capacity_comparison_keeps_v6_conditioning_and_losses():
    configs = {v: load_runtime_config(ROOT / PAIRED.CONFIGS[v], "cgan") for v in ("v6", "v8")}
    PAIRED.verify_training_setup(configs)
    assert PAIRED.model_contract(configs["v6"]) == PAIRED.model_contract(configs["v8"])
    assert PAIRED.model_contract(configs["v8"])["version"] == 2


def test_full_rgb_comparison_changes_only_input_visibility():
    configs = {
        v: load_runtime_config(ROOT / PAIRED.CONFIGS[v], "cgan") for v in ("v6", "full_rgb")
    }
    PAIRED.verify_training_setup(configs)
    old = PAIRED.model_contract(configs["v6"])
    assert PAIRED.model_contract(configs["full_rgb"]) == {
        **old, "version": 4, "rgb_input": "full_rgb",
    }
    configs["full_rgb"]["model"]["generator_base_channels"] = 64
    with pytest.raises(ValueError, match="Uncontrolled model change"):
        PAIRED.verify_training_setup(configs)


def test_skip_comparison_changes_only_gate_and_contract():
    configs = {
        v: load_runtime_config(ROOT / PAIRED.CONFIGS[v], "cgan")
        for v in ("full_rgb", "gated_skips")
    }
    PAIRED.verify_training_setup(configs)
    old = PAIRED.model_contract(configs["full_rgb"])
    new = PAIRED.model_contract(configs["gated_skips"])
    assert new["version"] == 5 and "skip_gate" not in old
    assert new["skip_gate"]["deep_encoder"] == "ungated_full_rgb"
    assert {k: v for k, v in new.items() if k != "skip_gate"} == {**old, "version": 5}
    configs["gated_skips"]["losses"]["au_weight"] = 9.
    with pytest.raises(ValueError, match="differs"):
        PAIRED.verify_training_setup(configs)


@pytest.mark.parametrize("section,key,value", [
    ("model", "generator_base_channels", 48),
    ("model", "generator", "conditional_unet_adain_au_spatial"),
    ("model", "discriminator_base_channels", 128),
    ("training", "batch_size", 48),
    ("losses", "au_weight", 9.0),
    ("output", "alphas", [0.0, 1.0]),
])
def test_capacity_comparison_rejects_additional_training_changes(section, key, value):
    configs = {v: load_runtime_config(ROOT / PAIRED.CONFIGS[v], "cgan") for v in ("v6", "v8")}
    configs["v8"][section][key] = value
    with pytest.raises(ValueError, match="change|differs"):
        PAIRED.verify_training_setup(configs)
