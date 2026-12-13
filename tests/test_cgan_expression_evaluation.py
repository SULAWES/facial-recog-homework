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


@pytest.mark.parametrize("split", ["val", "test"])
def test_strict_joint_and_quality_protocols_match_frozen_template(tmp_path, split):
    reports, images = tmp_path / "reports", tmp_path / "images"
    base = load_runtime_config(scale.TEMPLATE[split], "joint_eval")
    quality = scale.quality_config(split, images, reports)
    filename = scale.save_config(reports, "quality", quality, "quality_eval")
    assert load_runtime_config(filename, "quality_eval") == quality
    assert quality["data"]["split"] == split
    assert len(quality["runs"]) == len(scale.RUNS) * len(scale.LABELS)
    roots = {row["root"] for row in quality["runs"]}
    for label in scale.LABELS:
        cfg = scale.joint_config(split, images, reports, label)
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


def test_latency_uses_only_best_models_on_same_val_subset(tmp_path, monkeypatch):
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
    scale.latency(tmp_path)
    assert seen == [paired.CONFIGS[key] for key in ("v6", "v8", "expression_scale")]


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
