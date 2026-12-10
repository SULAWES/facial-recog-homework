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


def test_structure_comparison_checks_all_authorized_changes():
    configs = {
        v: load_runtime_config(ROOT / PAIRED.CONFIGS[v], "cgan") for v in ("v6", "structure_rgb")
    }
    PAIRED.verify_training_setup(configs)
    contract = PAIRED.model_contract(configs["structure_rgb"])
    assert contract["version"] == 6
    assert contract["training_objective"]["selection_metric"] == "non_adv_total"
    configs["structure_rgb"]["training"]["diagnostic_gate"]["max_high_au_ratio"] = 1.2
    with pytest.raises(ValueError, match="Uncontrolled training"):
        PAIRED.verify_training_setup(configs)


@pytest.mark.parametrize("section,key,value", [
    ("model", "rgb_semantic_channels", 32),
    ("losses", "push_mode", "endpoint"),
    ("losses", "au_weight", 9.),
    ("training", "selection_metric", "total"),
    ("output", "alphas", [0., 1.]),
    ("evaluation", "proxy_seed", 123),
])
def test_structure_comparison_rejects_uncontrolled_changes(section, key, value):
    configs = {
        v: load_runtime_config(ROOT / PAIRED.CONFIGS[v], "cgan") for v in ("v6", "structure_rgb")
    }
    configs["structure_rgb"][section][key] = value
    with pytest.raises(ValueError, match="change|differs"):
        PAIRED.verify_training_setup(configs)


def test_completion_audit_selects_non_adversarial_minimum_and_first_tie():
    config = {"training": {"selection_metric": "non_adv_total"}}
    history = [
        dict(epoch=i, validation=dict(total=total, non_adv_total=non_adv),
             best_validation_loss=non_adv, selection_metric="non_adv_total",
             selection_value=non_adv)
        for i, total, non_adv in ((1, 1., 5.), (2, 100., 3.), (3, 200., 3.))
    ]
    metric, best = PAIRED.selected_history_row(config, history)
    assert metric == "non_adv_total" and best["epoch"] == 2
    history[1]["best_validation_loss"] = 1.
    with pytest.raises(ValueError, match="History best"):
        PAIRED.selected_history_row(config, history)


@pytest.mark.parametrize("tamper", [None, "history", "reported", "checkpoint", "pause", "exit"])
def test_completion_audit_requires_actual_gate_pause_and_preserved_checkpoint(tmp_path, tamper):
    import json

    from test_cgan_diagnostics import gate, validation

    from facial_recog.core.utils import write_json

    diagnostic = gate()
    history = [dict(epoch=3, validation=validation())]
    config = {"output": {"checkpoint_dir": "checkpoints/test"}}
    directory = tmp_path / config["output"]["checkpoint_dir"]
    directory.mkdir(parents=True)
    run_root = tmp_path / "run"
    run_root.mkdir()
    checkpoint = directory / "diagnostic_epoch_003.pt"
    checkpoint.write_bytes(b"fixed diagnostic checkpoint")
    digest = PAIRED.sha256(checkpoint)
    saved = {**diagnostic.evaluate(history), "checkpoints": {checkpoint.name: digest}}
    write_json(directory / "diagnostic_gate.json", saved)
    write_json(run_root / "diagnostic_gate.json", saved)
    write_json(run_root / "process_exit.json", dict(exit_code=0, status="paused_gate_pass"))
    write_json(run_root / "continuation_start.json", dict(
        resume_checkpoint=str(checkpoint.relative_to(tmp_path)), resume_sha256=digest,
        resume_epoch=3, target_epoch=30, scheduler_T_max=30,
        gate_reported_to_user_before_continuing=True, training_commit="training-commit",
    ))
    write_json(run_root / "continuation_exit.json", dict(exit_code=0, status="completed"))
    if tamper == "history":
        history[0]["validation"]["by_alpha"]["0.5"]["source_cosine"] = .9
    elif tamper == "checkpoint":
        checkpoint.write_bytes(b"changed")
    elif tamper in {"reported", "pause", "exit"}:
        filename = {"reported": "diagnostic_gate.json", "pause": "process_exit.json",
                    "exit": "continuation_exit.json"}[tamper]
        record = json.loads((run_root / filename).read_text())
        record["status"] = "changed"
        write_json(run_root / filename, record)
    # The gate math is real; only the file-loading factory is substituted for this tiny fixture.
    from unittest.mock import patch

    with patch.object(PAIRED.EpochDiagnosticGate, "from_config", return_value=diagnostic):
        if tamper:
            with pytest.raises(ValueError):
                PAIRED.audit_staged_run(tmp_path, config, history,
                                        {"training_commit": "training-commit"}, run_root)
        else:
            result = PAIRED.audit_staged_run(tmp_path, config, history,
                                           {"training_commit": "training-commit"}, run_root)
            assert result["process_exit"]["status"] == "completed"
            assert result["diagnostic_gate"]["passed"] is True


@pytest.mark.parametrize("split", ["val", "test"])
def test_pair_generation_selects_requested_manifest_split(tmp_path, monkeypatch, split):
    from argparse import Namespace

    import torch

    config = load_runtime_config(ROOT / PAIRED.CONFIGS["v6"], "cgan")

    class SelectedSplit(Exception):
        pass

    def dataset(root, manifest, selected_split, **kwargs):
        assert selected_split == split
        assert kwargs["canvas_size"] == (256, 256)
        assert kwargs["missing_geometry"] == "skip"
        raise SelectedSplit

    monkeypatch.setattr(PAIRED, "AnonymizationDataset", dataset)
    args = Namespace(output_root=str(tmp_path / "images"), report_root=str(tmp_path / "reports"),
                     split=split, device="cpu", limit=None)
    with pytest.raises(SelectedSplit):
        PAIRED.generate(args, ROOT, {"v6": config}, torch.nn.Identity(), None, {})


@pytest.mark.parametrize("split,suffix", [("test", ""), ("val", "_val")])
def test_val_default_outputs_are_isolated_from_historical_test(monkeypatch, split, suffix):
    monkeypatch.setattr(PAIRED.torch, "set_num_threads", lambda value: None)
    monkeypatch.setattr(PAIRED, "LibreFaceAUTeacher", lambda *args: object())
    monkeypatch.setattr(PAIRED, "audit", lambda *args: {})
    observed = []
    monkeypatch.setattr(PAIRED, "generate", lambda args, *rest: observed.append(args))
    PAIRED.main(["--comparison", "structure-rgb", "--split", split, "--project-root", str(ROOT)])
    assert observed[0].split == split
    expected = "outputs/anonymized_cgan_structure_rgb_bottleneck_paired" + suffix
    assert observed[0].output_root == expected
    assert observed[0].report_root.endswith("cgan_structure_rgb_bottleneck_paired" + suffix)
