import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from facial_recog.core.config import load_runtime_config
from scripts.eval import cgan_expression_scale as scale
from scripts.eval import compare_cgan_v4_v5 as paired


def configs():
    return {
        key: load_runtime_config(paired.CONFIGS[key], "cgan")
        for key in ("v6", "v8", "expression_scale")
    }


@pytest.mark.parametrize("section,key,value", [
    ("losses", "au_weight", 8.0),
    ("training", "epochs", 20),
    ("guidance", "privacy_weight", 4.0),
    ("output", "inference_root", "outputs/anonymized_cgan_expression_scale"),
])
def test_au_balance_changes_only_one_hyperparameter(section, key, value):
    models = configs()
    first = models.pop("expression_scale")
    candidate = load_runtime_config(paired.CONFIGS["expression_balance"], "cgan")
    models["expression_balance"] = candidate
    paired.verify_training_setup(models)
    assert first["losses"]["au_weight"] == 8.0 and candidate["losses"]["au_weight"] == 24.0
    assert paired.model_contract(first) == paired.model_contract(candidate)
    candidate[section][key] = value
    with pytest.raises(ValueError, match="AU weight ablation"):
        paired.verify_training_setup(models)


@pytest.mark.parametrize("section,key,value", [
    ("training", "epochs", 30),
    ("training", "batch_size", 32),
    ("model", "generator_base_channels", 48),
    ("evaluation", "proxy_seed", 7),
    ("output", "alphas", [0, 1]),
    ("output", "checkpoint_dir", "checkpoints/anonymizer/cgan_alpha_v8_capacity64"),
])
def test_scale_controls_and_output_isolation(section, key, value):
    models = configs()
    paired.verify_training_setup(models)
    models["expression_scale"][section][key] = value
    with pytest.raises(ValueError, match="Expression|expression"):
        paired.verify_training_setup(models)


@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
def test_guidance_audit_reconstructs_weighted_loss_and_alpha_masks(alpha):
    settings = configs()["expression_scale"]["guidance"]
    row = dict(
        emotion_kl=0.1, glint_push=0.2 if alpha > 0 else 0,
        glint_recovery=0 if alpha > 0 else 0.4,
        glint_bound=0.004 + 0.996 * (1 - alpha) ** 2.5,
        guidance_weighted=1.75 if alpha > 0 else 0.95,
    )
    assert paired.verify_guidance_loss(row, settings, alpha) == pytest.approx(
        row["guidance_weighted"]
    )
    with pytest.raises(ValueError, match="Guidance loss"):
        paired.verify_guidance_loss({**row, "emotion_kl": 0.0}, settings, alpha)
    with pytest.raises(ValueError, match="Glint bound"):
        paired.verify_guidance_loss({**row, "glint_bound": 0.0}, settings, alpha)
    field, weight = ("glint_push", 8) if alpha == 0 else ("glint_recovery", 2)
    row[field] = 0.1
    row["guidance_weighted"] += 0.1 * weight
    with pytest.raises(ValueError, match="wrong alpha"):
        paired.verify_guidance_loss(row, settings, alpha)


def test_generation_requires_explicit_split_and_rejects_collisions(tmp_path):
    options = ["--comparison", "expression-scale"]
    with pytest.raises(SystemExit):
        paired.main(options)
    for destination in ("--output-root", "--report-root"):
        with pytest.raises(ValueError, match="already exists"):
            paired.main([
                *options, "--project-root", str(tmp_path), "--split", "val", destination, ".",
            ])
    with pytest.raises(ValueError, match="restricted"):
        scale.locations("test", smoke=True)
    paths = (*scale.locations("val"), *scale.locations("val", smoke=True),
             *scale.locations("test"))
    assert len(set(paths)) == len(paths)


def test_verify_evaluators_rejects_different_weights(monkeypatch):
    monkeypatch.setattr(paired, "sha256", lambda p: "different")
    with pytest.raises(ValueError, match="Frozen scratch"):
        scale.verify_evaluators("val")


def test_trial_paths_and_prior_validation_never_select_an_extra_test_candidate():
    variant = "expression_balance"
    images, reports = scale.locations("val", variant=variant)
    assert images.name == "anonymized_cgan_expression_balance_paired_val"
    assert reports.name == "cgan_expression_balance_paired_val"
    assert scale.prior_validation_runs("val", variant) == {
        "expression_scale_best": scale.locations("val")[1],
    }
    assert scale.prior_validation_runs("test", variant) == {}
    assert scale.prior_validation_runs("val", scale.DEFAULT) == {}
    with pytest.raises(ValueError, match="label"):
        scale.joint_config("val", images, reports, "expression_scale_best", variant)
    with pytest.raises(ValueError, match="variant"):
        scale.locations("val", variant="typo")


def test_archive_integrity_guard(tmp_path):
    path = tmp_path / "arrays.npz"
    np.savez(path, hits=[0, 1])
    digest = paired.sha256(path)
    assert scale.verified_archive(path, digest)["hits"].tolist() == [0, 1]
    np.savez(path, hits=[1, 1])
    with pytest.raises(ValueError, match="Changed prediction"):
        scale.verified_archive(path, digest)


@pytest.mark.parametrize("variant", paired.EXPRESSION_VARIANTS)
@pytest.mark.parametrize("split", ["val", "test"])
def test_strict_joint_and_quality_protocols_match_frozen_template(tmp_path, split, variant):
    reports, images = tmp_path / "reports", tmp_path / "images"
    base = load_runtime_config(scale.TEMPLATE[split], "joint_eval")
    quality = scale.quality_config(split, images, reports, variant)
    filename = scale.save_config(reports, "quality", quality, "quality_eval")
    assert load_runtime_config(filename, "quality_eval") == quality
    assert quality["data"]["split"] == split
    assert len(quality["runs"]) == len(scale.RUNS) * len(scale.labels_for(variant))
    roots = {row["root"] for row in quality["runs"]}
    for label in scale.labels_for(variant):
        cfg = scale.joint_config(split, images, reports, label, variant)
        scale.save_config(reports, label, cfg, "joint_eval")
        for key in ("models", "privacy", "utility", "data"):
            assert cfg[key] == base[key]
        for run in cfg["anonymized"]["runs"]:
            assert str(Path(cfg["anonymized"]["root"]) / run) in roots
        with pytest.raises(FileExistsError):
            scale.save_config(reports, label, cfg, "joint_eval")
    table = Path(quality["output"]["table"])
    table.parent.mkdir(parents=True)
    table.touch()
    with pytest.raises(FileExistsError):
        scale.save_config(reports, "new_quality", quality, "quality_eval")


@pytest.mark.parametrize("variant", paired.EXPRESSION_VARIANTS)
def test_latency_uses_only_best_models_on_same_val_subset(tmp_path, monkeypatch, variant):
    seen = []

    def run(args):
        assert args.cgan_only
        cfg = load_runtime_config(args.config, "latency_benchmark")
        assert cfg["data"]["split"] == "val" and cfg["cgan"]["alpha"] == 1.0
        model = load_runtime_config(cfg["cgan"]["config"], "cgan")
        assert cfg["cgan"]["checkpoint"] == model["output"]["checkpoint_dir"] + "/best.pt"
        assert cfg["cgan"]["calibration_path"] == model["aux_identity"]["calibration_path"]
        seen.append(cfg["cgan"]["config"])
        return {"rows": [{"method": "cgan", "batch_size": size} for size in (1, 96)]}

    monkeypatch.setattr(scale.benchmark_anonymizers, "benchmark", run)
    scale.latency(tmp_path, variant)
    assert seen == [paired.CONFIGS[key] for key in ("v6", "v8", variant)]


def test_identity_bootstrap_is_paired_and_macro_uses_original_classes():
    labels = np.array([7, 7, 7, 42])
    original, baseline, candidate = [np.eye(7)[k] for k in (
        [0, 0, 0, 1], [0, 0, 0, 0], [0, 0, 1, 1],
    )]
    scores = scale.compare_expressions(original, baseline, candidate, labels)
    assert scores["ecr"]["baseline"] == scores["ecr"]["candidate"] == 0.75
    assert scores["ecr"]["ci95"] == pytest.approx([-1 / 3, 1])
    assert scores["macro_ecr"]["delta"] == pytest.approx(1 / 3)
    assert scores["macro_ecr"]["ci95"] == pytest.approx([1 / 3, 1 / 3])
    assert 0 < scores["macro_ecr"]["valid_draws"] < 5000
    assert scores == scale.compare_expressions(original, baseline, candidate, labels)
    with pytest.raises(ValueError, match="shapes"):
        scale.compare_means([0], [0, 1], labels)
    with pytest.raises(ValueError, match="Non-finite"):
        scale.compare_means(labels, [0, 0, np.nan, 0], labels)


def test_non_neutral_uses_original_predictions_only():
    labels = np.array([1, 2, 3, 3])
    original = np.eye(7)[[4, 4, 0, 3]]
    before = np.eye(7)[[1, 3, 0, 3]]
    after = np.eye(7)[[4, 4, 4, 3]]
    result = scale.compare_expressions(original, before, after, labels)
    assert result["ecr"]["delta"] == 0.25
    subset = result["non_neutral_ecr"]
    assert subset["delta"] == -0.5
    assert subset["samples"] == 2 and subset["identities"] == 1
    neutral = np.eye(7)[[4] * len(labels)]
    assert scale.compare_expressions(neutral, before, after, labels)["non_neutral_ecr"] is None


def test_pairing_audit_refuses_tampered_proxy_file(tmp_path, monkeypatch):
    monkeypatch.setitem(scale.HISTORY, "val", tmp_path)
    metadata = {"split": "val", "teacher": {}, "au_order": [], "samples": 2604,
                "proxy_pairing_sha256": "stale"}
    (tmp_path / "pins_au_comparison.json").write_text(json.dumps(metadata))
    (tmp_path / "proxy_pairing.json").write_text("{}")
    with pytest.raises(ValueError, match="proxy assignment"):
        scale.audit_pairing("val", tmp_path, tmp_path)


def test_replayed_pngs_compare_decoded_pixels_across_compression_levels(tmp_path):
    old, new = tmp_path / "source", tmp_path / "paired"
    old.mkdir()
    new.mkdir()
    pixels = np.zeros((256, 256, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(old / "example.png", compress_level=0)
    Image.fromarray(pixels).save(new / "example.png", compress_level=9)
    assert scale.verify_pngs(old, new, ["example.jpg"]) == 1
    pixels[127, 128, 0] = 1
    Image.fromarray(pixels).save(new / "example.png")
    with pytest.raises(AssertionError, match="example.png"):
        scale.verify_pngs(old, new, ["example.jpg"])


def test_audit_requires_the_configured_eye_mouth_objective():
    base = configs()["expression_scale"]["guidance"]
    settings = {**base, "eye_mouth_weight": 2.5}
    m = dict(emotion_kl=0.2, glint_push=0.1, glint_recovery=0, guidance_weighted=1.6)
    assert paired.verify_guidance_loss({**m, "eye_mouth": 0.2}, settings) == pytest.approx(1.6)
    with pytest.raises(ValueError, match="supervision contract"):
        paired.verify_guidance_loss(m, settings)
    with pytest.raises(ValueError, match="supervision contract"):
        paired.verify_guidance_loss({**m, "eye_mouth": 0}, base)
    with pytest.raises(ValueError, match="Guidance loss"):
        paired.verify_guidance_loss({**m, "eye_mouth": 0.3}, settings)
    with pytest.raises(ValueError, match="Invalid eye/mouth"):
        paired.verify_guidance_loss({**m, "eye_mouth": -1}, settings)


@pytest.mark.parametrize("section,key,value", [
    ("model", "discriminator_layers", 4),
    ("losses", "adversarial_weight", 1.0),
    ("losses", "au_weight", 8.0),
    ("guidance", "eye_mouth_weight", 1.5),
    ("guidance", "temperature", 3.0),
    ("training", "selection_metric", "total"),
    ("output", "checkpoint_dir", "checkpoints/anonymizer/cgan_expression_balance"),
])
def test_fidelity_trial_controls_and_prior_archives(section, key, value):
    models = configs()
    prior = models.pop("expression_scale")
    variant = "expression_fidelity"
    candidate = load_runtime_config(paired.CONFIGS[variant], "cgan")
    models[variant] = candidate
    paired.verify_training_setup(models)
    assert paired.model_contract(prior) != paired.model_contract(candidate)
    assert set(scale.prior_validation_runs("val", variant)) == {
        "expression_scale_best", "expression_balance_best",
    }
    assert scale.prior_validation_runs("test", variant) == {}
    candidate[section][key] = value
    with pytest.raises(ValueError, match="fidelity trial"):
        paired.verify_training_setup(models)


def test_curve_is_val_only_and_keeps_anchor_configs_unchanged(tmp_path):
    variant = "expression_scale"
    for split, comparison in [("test", "expression-scale"), ("val", "v6-v8")]:
        with pytest.raises(SystemExit):
            paired.main(["--comparison", comparison, "--split", split, "--val-curve"])
    with pytest.raises(ValueError, match="restricted"):
        scale.locations("test", curve=True)
    with pytest.raises(ValueError, match="restricted"):
        scale.level_names("test", True)
    locations = [
        path for curve in (False, True) for smoke in (False, True)
        for path in scale.locations("val", smoke, variant=variant, curve=curve)
    ]
    assert len(set(locations)) == 8
    images, reports = scale.locations("val", variant=variant, curve=True)
    assert images.name == "anonymized_cgan_expression_scale_curve_val"
    assert reports.name == "cgan_expression_scale_curve_val"
    cfg = scale.quality_config("val", images, reports, variant, curve=True)
    scale.save_config(tmp_path, "quality_curve", cfg, "quality_eval")
    assert len(cfg["runs"]) == 3 * 11
    quality = {row["root"]: row["strength"] for row in cfg["runs"]}
    for label in scale.labels_for(variant):
        joint = scale.joint_config("val", images, reports, label, variant, curve=True)
        scale.save_config(tmp_path, label, joint, "joint_eval")
        names = joint["anonymized"]["runs"]
        assert [quality[str(images / label / k)] for k in names] == [i / 10 for i in range(11)]
        assert tuple(names[::5]) == scale.RUNS
        model = load_runtime_config(paired.CONFIGS[label.removesuffix("_best")], "cgan")
        assert paired.model_contract(model)["evaluation"]["alphas"] == list(scale.LEVELS)


def test_privacy_budget_uses_both_limits_no_fer_and_no_interpolation():
    def row(level, tar, top1):
        return dict(run=str(level), strength=level, privacy=dict(
            paired_tar_at_val_far=tar, closed_set=dict(top1=top1),
        ))
    anchors = [row(0, 0.8, 0.4), row(0.5, 0.5, 0.2), row(1, 0.2, 0.05)]
    alternatives = [
        row(0, 0.12, 0.02), row(0.5, 0.49, 0.21), row(0.6, 0.51, 0.15),
        row(0.7, 0.4, 0.19), row(0.9, 0.17, 0.06), row(1, 0.21, 0.03),
    ]
    assert scale.privacy_budget_points(anchors, alternatives) == {"0.5": 0.7, "1": None}
    alternatives.append(row(0.8, 0.2, 0.05))
    assert scale.privacy_budget_points(anchors, alternatives) == {"0.5": 0.7, "1": 0.8}


@pytest.mark.parametrize("section,key,value", [
    ("model", "discriminator_layers", 4), ("losses", "push_mode", "endpoint"),
    ("losses", "push_weight", 8.0), ("guidance", "privacy_weight", 4.0),
    ("output", "checkpoint_dir", "checkpoints/anonymizer/cgan_expression_fidelity"),
])
def test_privacy_trial_preserves_training_protocol(section, key, value):
    models = configs()
    models.pop("expression_scale")
    variant = "expression_privacy"
    candidate = load_runtime_config(paired.CONFIGS[variant], "cgan")
    models[variant] = candidate
    paired.verify_training_setup(models)
    assert paired.model_contract(candidate)["training_objective"] == {
        "push_mode": "condition_cosine",
        "push_bound": "clamp(cosine(source,slerp_condition),0,1)",
        "push_reduction": "batch_mean_zero_at_alpha_zero",
        "push_active_above": 1e-6,
        "push_weight": 4.0,
        "selection_metric": "non_adv_total",
    }
    assert set(scale.prior_validation_runs("val", variant)) == {
        "expression_scale_best", "expression_balance_best", "expression_fidelity_best",
    }
    assert scale.prior_validation_runs("test", variant) == {}
    candidate[section][key] = value
    with pytest.raises(ValueError, match="privacy trial"):
        paired.verify_training_setup(models)


def test_stronger_glint_only_changes_second_recognizer_schedule():
    models = configs()
    base = models.pop("expression_scale")
    variant = "expression_glint"
    candidate = load_runtime_config(paired.CONFIGS[variant], "cgan")
    models[variant] = candidate
    paired.verify_training_setup(models)
    prior = load_runtime_config(paired.CONFIGS["expression_privacy"], "cgan")
    assert candidate["guidance"] == {
        **prior["guidance"], "privacy_weight": 16.0, "privacy_power": 3.5,
    }
    assert candidate["losses"] == prior["losses"]
    assert paired.model_contract(prior) != paired.model_contract(candidate)
    assert set(scale.prior_validation_runs("val", variant)) == {
        "expression_scale_best", "expression_balance_best",
        "expression_fidelity_best", "expression_privacy_best",
    }
    assert scale.prior_validation_runs("test", variant) == {}
    for key in ("privacy_weight", "privacy_power"):
        settings = {**candidate["guidance"], key: prior["guidance"][key]}
        with pytest.raises(ValueError, match="Glint trial"):
            paired.verify_expression_trial(base, {**candidate, "guidance": settings}, variant)


def test_adversarial_trial_only_restores_the_original_gan_weight():
    models = configs()
    base = models.pop("expression_scale")
    variant = "expression_adversarial"
    candidate = load_runtime_config(paired.CONFIGS[variant], "cgan")
    models[variant] = candidate
    paired.verify_training_setup(models)
    prior = load_runtime_config(paired.CONFIGS["expression_glint"], "cgan")
    assert candidate["losses"] == {**prior["losses"], "adversarial_weight": 1.0}
    for key in prior.keys() - {"experiment", "output", "losses"}:
        assert candidate[key] == prior[key]
    assert paired.model_contract(prior) == paired.model_contract(candidate)
    old = {"metadata": {"experiment": prior["experiment"]}}
    with pytest.raises(ValueError, match="experiment"):
        paired.verify_guided_checkpoint(old, candidate["experiment"], 1.0)
    assert set(scale.prior_validation_runs("val", variant)) == {
        *scale.prior_validation_runs("val", "expression_glint"), "expression_glint_best",
    }
    assert scale.prior_validation_runs("test", variant) == {}
    for section, key, value in (
        ("losses", "adversarial_weight", 2.0), ("model", "discriminator_layers", 4),
        ("guidance", "eye_mouth_weight", 1.0), ("guidance", "privacy_power", 2.5),
    ):
        changed = {**candidate, section: {**candidate[section], key: value}}
        with pytest.raises(ValueError, match="adversarial weight trial"):
            paired.verify_expression_trial(base, changed, variant)


def test_contour_trial_removes_only_eye_mouth_supervision():
    models = configs()
    reference = models.pop("expression_scale")
    variant = "expression_contour"
    candidate = load_runtime_config(paired.CONFIGS[variant], "cgan")
    prior = load_runtime_config(paired.CONFIGS["expression_adversarial"], "cgan")
    paired.verify_training_setup({**models, variant: candidate})
    assert candidate["guidance"] == {
        k: v for k, v in prior["guidance"].items() if k != "eye_mouth_weight"
    }
    assert "eye_mouth" not in paired.model_contract(candidate)["guidance"]
    assert paired.model_contract(prior) != paired.model_contract(candidate)
    for key in prior.keys() - {"experiment", "output", "guidance"}:
        assert candidate[key] == prior[key]
    assert set(scale.prior_validation_runs("val", variant)) == {
        *scale.prior_validation_runs("val", "expression_adversarial"),
        "expression_adversarial_best",
    }
    assert scale.prior_validation_runs("test", variant) == {}
    with pytest.raises(ValueError, match="eye/mouth loss ablation"):
        paired.verify_expression_trial(
            reference, {**candidate, "guidance": prior["guidance"]}, variant
        )


def test_deep_discriminator_only_changes_balance_patchgan_depth():
    models = configs()
    reference = models.pop("expression_scale")
    variant = "expression_deep_discriminator"
    baseline = load_runtime_config(paired.CONFIGS["expression_balance"], "cgan")
    candidate = load_runtime_config(paired.CONFIGS[variant], "cgan")
    paired.verify_training_setup({**models, variant: candidate})
    assert baseline["model"]["discriminator_layers"] == 4
    assert candidate == {
        **baseline,
        "experiment": "M2-Core-1-cGAN-expression-deep-discriminator",
        "model": {**baseline["model"], "discriminator_layers": 5},
        "output": {
            **baseline["output"],
            "checkpoint_dir": f"checkpoints/anonymizer/cgan_{variant}",
            "inference_root": f"outputs/anonymized_cgan_{variant}",
        },
    }
    assert "expression_balance_best" in scale.prior_validation_runs("val", variant)
    assert scale.prior_validation_runs("test", variant) == {}
    for section, key, value in (
        ("model", "discriminator_layers", 4), ("losses", "adversarial_weight", 2.0),
        ("guidance", "eye_mouth_weight", 2.5), ("guidance", "privacy_weight", 16.0),
        ("losses", "push_mode", "condition_cosine"), ("losses", "au_weight", 8.0),
    ):
        changed = {**candidate, section: {**candidate[section], key: value}}
        with pytest.raises(ValueError, match="discriminator depth ablation"):
            paired.verify_expression_trial(reference, changed, variant)


def test_verify_identity_hinge_reduction():
    metrics = dict(push_upper_bound=.1, push_violation_fraction=.4, push=.13, source_cosine=.2)
    paired.verify_condition_push(metrics)
    paired.verify_condition_push(metrics, 1.0)
    paired.verify_condition_push(
        dict(metrics, push_upper_bound=1., push_violation_fraction=0, push=0), 0.0
    )
    with pytest.raises(ValueError, match="inactive"):
        paired.verify_condition_push(metrics, 0.0)
    with pytest.raises(ValueError, match="mean excess"):
        paired.verify_condition_push(dict(metrics, push=.05), .5)
    with pytest.raises(ValueError, match="statistics"):
        paired.verify_condition_push(dict(metrics, push_upper_bound=1.5))
    with pytest.raises(ValueError, match="reduction"):
        paired.verify_condition_push(dict(metrics, push_violation_fraction=.1))
