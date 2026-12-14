from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from facial_recog.core.config import load_runtime_config, load_yaml

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_CONFIGS = {
    "configs/anonymizer/geoanon_v1.yaml": "geoanon",
    "configs/anonymizer/geoanon_v2.yaml": "geoanon",
    "configs/eval/joint_geoanon_v1.yaml": "joint_eval",
    "configs/eval/external_val.yaml": "external_eval",
    "configs/eval/joint_cgan_v6_best_test_m3_pretrained.yaml": "joint_eval",
    "configs/eval/joint_cgan_structure_rgb_best_test_m3_pretrained.yaml": "joint_eval",
    "configs/eval/joint_cgan_v6_best_val_m3_pretrained.yaml": "joint_eval",
    "configs/eval/joint_cgan_structure_rgb_best_val_m3_pretrained.yaml": "joint_eval",
    "configs/anonymizer/controlnet_sampling_negative.yaml": "controlnet",
    "configs/eval/joint_controlnet_sampling_negative.yaml": "joint_eval",
    "configs/anonymizer/controlnet_sampling_prompt_negative.yaml": "controlnet",
    "configs/eval/joint_controlnet_sampling_prompt_negative.yaml": "joint_eval",
    "configs/anonymizer/controlnet_sampling_cfg2.yaml": "controlnet",
    "configs/eval/joint_controlnet_sampling_cfg2.yaml": "joint_eval",
    "configs/anonymizer/controlnet_sampling_cfg4p5.yaml": "controlnet",
    "configs/eval/joint_controlnet_sampling_cfg4p5.yaml": "joint_eval",
    "configs/anonymizer/controlnet_sampling_end0p75.yaml": "controlnet",
    "configs/eval/joint_controlnet_sampling_end0p75.yaml": "joint_eval",
    "configs/anonymizer/controlnet_sampling_align_color.yaml": "controlnet",
    "configs/eval/joint_controlnet_sampling_align_color.yaml": "joint_eval",
    "configs/eval/quality_controlnet_sampling.yaml": "quality_eval",

    "configs/eval/joint_controlnet_val_dense_band.yaml": "joint_eval",
    "configs/eval/quality_controlnet_val_dense_band.yaml": "quality_eval",
    "configs/eval/joint_controlnet_val_baseline.yaml": "joint_eval",
    "configs/eval/joint_controlnet_val_dense.yaml": "joint_eval",
    "configs/eval/quality_controlnet_val_baseline.yaml": "quality_eval",
    "configs/eval/quality_controlnet_val_dense.yaml": "quality_eval",
    "configs/eval/joint_val_v6_best.yaml": "joint_eval",
    "configs/eval/joint_val_v6_last.yaml": "joint_eval",
    "configs/eval/joint_val_structure_rgb_best.yaml": "joint_eval",
    "configs/eval/joint_val_structure_rgb_last.yaml": "joint_eval",
    "configs/eval/quality_cgan_val.yaml": "quality_eval",

    "configs/eval/joint_cgan_structure_rgb_last_structure_rgb_comparison.yaml": "joint_eval",
    "configs/eval/joint_cgan_structure_rgb_best_structure_rgb_comparison.yaml": "joint_eval",
    "configs/eval/joint_cgan_v6_last_structure_rgb_comparison.yaml": "joint_eval",
    "configs/eval/joint_cgan_v6_best_structure_rgb_comparison.yaml": "joint_eval",
    "configs/anonymizer/cgan_structure_rgb_bottleneck.yaml": "cgan",
    "configs/eval/joint_cgan_masked_rgb_best_input_comparison.yaml": "joint_eval",
    "configs/eval/joint_cgan_masked_rgb_last_input_comparison.yaml": "joint_eval",
    "configs/eval/joint_cgan_full_rgb_best_input_comparison.yaml": "joint_eval",
    "configs/eval/joint_cgan_full_rgb_best_skip_comparison.yaml": "joint_eval",
    "configs/eval/joint_cgan_full_rgb_last_skip_comparison.yaml": "joint_eval",
    "configs/eval/joint_cgan_gated_skips_best_skip_comparison.yaml": "joint_eval",
    "configs/eval/joint_cgan_gated_skips_last_skip_comparison.yaml": "joint_eval",
    "configs/eval/joint_cgan_full_rgb_last_input_comparison.yaml": "joint_eval",

    "configs/data.yaml": "data",
    "configs/face_id/scratch_r50.yaml": "face_id",
    "configs/face_id/pretrained_r50_imagenet.yaml": "face_id",
    "configs/fer/scratch_r18_cbam.yaml": "fer",
    "configs/fer/pretrained_r34_imagenet.yaml": "fer",
    "configs/anonymizer/baselines.yaml": "baseline",
    "configs/anonymizer/cgan_alpha.yaml": "cgan",
    "configs/anonymizer/cgan_alpha_v2.yaml": "cgan",
    "configs/anonymizer/cgan_alpha_v2_ada_cap05.yaml": "cgan",
    "configs/anonymizer/cgan_alpha_v2_ada_slow.yaml": "cgan",
    "configs/anonymizer/cgan_alpha_v2_ada_off.yaml": "cgan",
    "configs/anonymizer/cgan_alpha_v3_ada_statfix.yaml": "cgan",
    "configs/anonymizer/cgan_alpha_v4_au.yaml": "cgan",
    "configs/anonymizer/cgan_alpha_v5_au_conditioned.yaml": "cgan",
    "configs/anonymizer/cgan_alpha_v6_contour_decay.yaml": "cgan",
    "configs/anonymizer/cgan_alpha_v7_spatial_au.yaml": "cgan",
    "configs/anonymizer/cgan_alpha_v8_capacity64.yaml": "cgan",
    "configs/anonymizer/cgan_expression_scale.yaml": "cgan",
    "configs/anonymizer/cgan_expression_balance.yaml": "cgan",
    "configs/anonymizer/cgan_expression_fidelity.yaml": "cgan",
    "configs/anonymizer/cgan_expression_privacy.yaml": "cgan",
    "configs/anonymizer/cgan_expression_glint.yaml": "cgan",
    "configs/anonymizer/cgan_expression_adversarial.yaml": "cgan",
    "configs/anonymizer/cgan_expression_contour.yaml": "cgan",
    "configs/anonymizer/cgan_expression_deep_discriminator.yaml": "cgan",
    "configs/anonymizer/cgan_full_rgb_input.yaml": "cgan",
    "configs/anonymizer/cgan_full_rgb_gated_skips.yaml": "cgan",
    "configs/anonymizer/controlnet_organs512.yaml": "controlnet",
    "configs/eval/joint_controlnet_organs512_subset384.yaml": "joint_eval",
    "configs/eval/joint_controlnet_organs512.yaml": "joint_eval",
    "configs/anonymizer/controlnet_v1.yaml": "controlnet",
    "configs/preprocess/face_geometry.yaml": "face_geometry",
    "configs/eval/joint_cgan_alpha.yaml": "joint_eval",
    "configs/eval/joint_cgan_alpha_v2.yaml": "joint_eval",
    "configs/eval/joint_cgan_alpha_v2_ada_base.yaml": "joint_eval",
    "configs/eval/joint_cgan_alpha_v2_ada_cap05.yaml": "joint_eval",
    "configs/eval/joint_cgan_alpha_v2_ada_slow.yaml": "joint_eval",
    "configs/eval/joint_cgan_alpha_v2_ada_off.yaml": "joint_eval",
    "configs/eval/joint_cgan_alpha_v3_ada_statfix.yaml": "joint_eval",
    "configs/eval/joint_cgan_alpha_v4_au.yaml": "joint_eval",
    "configs/eval/joint_cgan_alpha_v5_au_conditioned.yaml": "joint_eval",
    "configs/eval/joint_cgan_v4_paired_v4_v5.yaml": "joint_eval",
    "configs/eval/joint_cgan_v5_paired_v4_v5.yaml": "joint_eval",
    "configs/eval/joint_cgan_v5_best_paired.yaml": "joint_eval",
    "configs/eval/joint_cgan_v5_last_paired.yaml": "joint_eval",
    "configs/eval/joint_cgan_v5_best_paired_v5_v6.yaml": "joint_eval",
    "configs/eval/joint_cgan_v5_last_paired_v5_v6.yaml": "joint_eval",
    "configs/eval/joint_cgan_v6_best_paired_v5_v6.yaml": "joint_eval",
    "configs/eval/joint_cgan_v6_last_paired_v5_v6.yaml": "joint_eval",
    "configs/eval/joint_cgan_v6_best_paired_v6_v7.yaml": "joint_eval",
    "configs/eval/joint_cgan_v6_last_paired_v6_v7.yaml": "joint_eval",
    "configs/eval/joint_cgan_v7_best_paired_v6_v7.yaml": "joint_eval",
    "configs/eval/joint_cgan_v7_last_paired_v6_v7.yaml": "joint_eval",
    "configs/eval/joint_cgan_v6_best_paired_v6_v8.yaml": "joint_eval",
    "configs/eval/joint_cgan_v6_last_paired_v6_v8.yaml": "joint_eval",
    "configs/eval/joint_cgan_v8_best_paired_v6_v8.yaml": "joint_eval",
    "configs/eval/joint_cgan_v8_last_paired_v6_v8.yaml": "joint_eval",
    "configs/eval/joint_pareto.yaml": "joint_eval",
    "configs/eval/joint_controlnet_v1.yaml": "joint_eval",
    "configs/eval/quality.yaml": "quality_eval",
    "configs/eval/quality_cgan_alpha_v2.yaml": "quality_eval",
    "configs/eval/quality_cgan_alpha_v2_ada.yaml": "quality_eval",
    "configs/eval/quality_cgan_alpha_v3_ada_statfix.yaml": "quality_eval",
    "configs/eval/quality_cgan_alpha_v4_au.yaml": "quality_eval",
    "configs/eval/quality_cgan_alpha_v5_au_conditioned.yaml": "quality_eval",
    "configs/eval/quality_controlnet_v1.yaml": "quality_eval",
    "configs/eval/latency.yaml": "latency_benchmark",
}


@pytest.mark.parametrize(
    ("path", "kind"),
    tuple(RUNTIME_CONFIGS.items()),
)
def test_runtime_configs_have_no_unknown_or_missing_fields(path: str, kind: str) -> None:
    assert load_runtime_config(ROOT / path, kind)  # type: ignore[arg-type]


def test_every_runtime_yaml_has_an_explicit_schema() -> None:
    discovered = {path.relative_to(ROOT).as_posix() for path in (ROOT / "configs").rglob("*.yaml")}
    assert discovered == set(RUNTIME_CONFIGS)


@pytest.mark.parametrize("end", [0, -0.1, 1.1, float("nan"), float("inf"), True, "0.75"])
def test_controlnet_rejects_invalid_control_guidance_end(tmp_path, end):
    config = load_yaml(ROOT / "configs/anonymizer/controlnet_v1.yaml")
    config["sampling"]["control_guidance_end"] = end
    path = tmp_path / "invalid_control_end.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="control_guidance_end"):
        load_runtime_config(path, "controlnet")


def test_controlnet_sampling_ablation_changes_are_isolated():
    prefix = ROOT / "configs/anonymizer"
    base = load_runtime_config(prefix / "controlnet_v1.yaml", "controlnet")
    variants = {name: load_runtime_config(prefix / f"controlnet_sampling_{name}.yaml",
                                          "controlnet")
                for name in ("negative", "prompt_negative", "cfg2", "cfg4p5",
                             "end0p75", "align_color")}
    for c in variants.values():
        for section in ("data", "training", "optimizer"):
            assert c[section] == base[section]
        assert c["sampling"]["strengths"] == [.8]
        assert c["seed"] == base["seed"]
    assert variants["negative"]["model"]["prompt"] == base["model"]["prompt"]
    assert variants["prompt_negative"]["model"]["negative_prompt"] == (
        variants["negative"]["model"]["negative_prompt"])
    for name, cfg in (("cfg2", 2), ("cfg4p5", 4.5)):
        assert variants[name]["model"] == variants["prompt_negative"]["model"]
        expected = dict(variants["prompt_negative"]["sampling"], guidance_scale=cfg)
        assert variants[name]["sampling"] == expected
    for name in ("end0p75", "align_color"):
        assert variants[name]["model"] == base["model"]
    assert variants["end0p75"]["composition"] == base["composition"]
    assert variants["align_color"]["sampling"]["control_guidance_end"] == 1
    assert variants["align_color"]["composition"] == dict(base["composition"], align_color=True)


def test_runtime_config_rejects_unknown_fields(tmp_path: Path) -> None:
    config = deepcopy(load_yaml(ROOT / "configs/fer/scratch_r18_cbam.yaml"))
    config["model"]["silently_ignored"] = True
    path = tmp_path / "invalid.yaml"
    import yaml

    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown=.*silently_ignored"):
        load_runtime_config(path, "fer")


def test_runtime_config_rejects_unsupported_declared_component(tmp_path: Path) -> None:
    config = deepcopy(load_yaml(ROOT / "configs/face_id/scratch_r50.yaml"))
    config["optimizer"]["name"] = "rmsprop"
    path = tmp_path / "invalid.yaml"
    import yaml

    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="face_id.optimizer.name"):
        load_runtime_config(path, "face_id")


def test_cgan_ada_target_uses_signed_statistic_range(tmp_path: Path) -> None:
    config = deepcopy(load_yaml(ROOT / "configs/anonymizer/cgan_alpha_v3_ada_statfix.yaml"))
    config["ada"]["target"] = -0.5
    path = tmp_path / "signed_target.yaml"
    import yaml

    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    assert load_runtime_config(path, "cgan")["ada"]["target"] == -0.5
    config["ada"]["target"] = -1.1
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match=r"\[-1, 1\]"):
        load_runtime_config(path, "cgan")


def test_cgan_rejects_unknown_ada_statistic(tmp_path: Path) -> None:
    config = deepcopy(load_yaml(ROOT / "configs/anonymizer/cgan_alpha_v3_ada_statfix.yaml"))
    config["ada"]["statistic"] = "positive_fraction"
    path = tmp_path / "wrong_statistic.yaml"
    import yaml

    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="cgan.ada.statistic"):
        load_runtime_config(path, "cgan")


@pytest.mark.parametrize("weight", [0, -1, float("nan"), float("inf"), True])
def test_cgan_au_rejects_invalid_weights(tmp_path: Path, weight) -> None:
    import yaml

    config = load_yaml(ROOT / "configs/anonymizer/cgan_alpha_v4_au.yaml")
    config["losses"]["au_weight"] = weight
    path = tmp_path / "invalid_au.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="au_weight"):
        load_runtime_config(path, "cgan")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("architecture", "resnet"),
        ("checkpoint_sha256", "bad"),
        ("checkpoint", ""),
        ("unused", True),
    ],
)
def test_cgan_au_rejects_invalid_teacher_fields(tmp_path: Path, field, value) -> None:
    import yaml

    config = load_yaml(ROOT / "configs/anonymizer/cgan_alpha_v4_au.yaml")
    config["aux_au"][field] = value
    path = tmp_path / "invalid_au.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="aux_au"):
        load_runtime_config(path, "cgan")


def test_cgan_au_requires_teacher_and_weight_together(tmp_path: Path) -> None:
    import yaml

    config = load_yaml(ROOT / "configs/anonymizer/cgan_alpha_v4_au.yaml")
    del config["aux_au"]
    path = tmp_path / "invalid_au.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="unknown=.*au_weight"):
        load_runtime_config(path, "cgan")
    config = load_yaml(ROOT / "configs/anonymizer/cgan_alpha_v4_au.yaml")
    del config["losses"]["au_weight"]
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="missing=.*au_weight"):
        load_runtime_config(path, "cgan")


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("model", "generator", "unknown_au_generator"),
        ("evaluation", "protocol", "random_first"),
        ("evaluation", "proxy_seed", True),
        ("evaluation", "proxy_seed", -1),
        ("losses", "expression_scope", "fade_with_alpha"),
        ("losses", "expression_weight", float("nan")),
    ],
)
def test_v5_rejects_invalid_conditioning_settings(tmp_path, section, key, value):
    config = load_yaml(ROOT / "configs/anonymizer/cgan_alpha_v5_au_conditioned.yaml")
    config[section][key] = value
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError):
        load_runtime_config(path, "cgan")


@pytest.mark.parametrize("section", ["aux_au", "evaluation"])
def test_v5_requires_teacher_and_shared_evaluation(tmp_path, section):
    config = load_yaml(ROOT / "configs/anonymizer/cgan_alpha_v5_au_conditioned.yaml")
    del config[section]
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="requires aux_au and evaluation"):
        load_runtime_config(path, "cgan")


@pytest.mark.parametrize(
    "key,value",
    [
        ("minimum_weight", -1),
        ("minimum_weight", 13),
        ("minimum_weight", float("nan")),
        ("minimum_weight", True),
        ("power", 0.5),
        ("power", float("inf")),
        ("power", True),
        ("unused", 1),
    ],
)
def test_v6_rejects_invalid_expression_decay(tmp_path, key, value):
    config = load_yaml(ROOT / "configs/anonymizer/cgan_alpha_v6_contour_decay.yaml")
    config["losses"]["expression_decay"][key] = value
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="expression_decay"):
        load_runtime_config(path, "cgan")


def test_expression_decay_requires_matching_scope_and_complete_settings(tmp_path):
    base = load_yaml(ROOT / "configs/anonymizer/cgan_alpha_v6_contour_decay.yaml")
    path = tmp_path / "invalid.yaml"
    variants = []
    for key in ("minimum_weight", "power"):
        config = deepcopy(base)
        del config["losses"]["expression_decay"][key]
        variants.append(config)
    config = deepcopy(base)
    del config["losses"]["expression_decay"]
    variants.append(config)
    config = deepcopy(base)
    config["losses"]["expression_scope"] = "alpha_zero"
    variants.append(config)
    for config in variants:
        path.write_text(yaml.safe_dump(config))
        with pytest.raises(ValueError, match="expression_decay"):
            load_runtime_config(path, "cgan")

@pytest.mark.parametrize(("section", "key", "value"), [
    ("data", "condition_mode", "rgb"),
    ("model", "init_controlnet", ""),
    ("composition", "contour_dilation", 3),
])
def test_organs512_rejects_invalid_condition_or_weights(tmp_path, section, key, value):
    config = load_yaml(ROOT / "configs/anonymizer/controlnet_organs512.yaml")
    config[section][key] = value
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError):
        load_runtime_config(path, "controlnet")
