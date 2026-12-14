"""Remote audit and paired generation; never changes training/checkpoint contracts.

Both models consume the exact same identity condition tensor. v4's historical
random proxy policy is explicitly overridden only for this controlled evaluation.
Also supports v5 best/last with identical inputs and separate checkpoint hashes.
The v5-v6, v6-v7 and v6-v8 comparisons include best and last from each training run.
AU is measured on PNG pixels with the training teacher, not independent labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from facial_recog.cli.generate_cgan import _alpha_name, _load_calibration
from facial_recog.core.config import load_runtime_config
from facial_recog.core.utils import seed_everything, write_json
from facial_recog.datasets.anonymizer import AnonymizationDataset
from facial_recog.datasets.transforms import save_png
from facial_recog.models.anonymizer.au import AU_ORDER, LibreFaceAUTeacher
from facial_recog.models.anonymizer.cgan import (
    AuxiliaryFaceEncoder,
    PatchDiscriminator,
    select_path_proxy_embeddings,
    spherical_interpolate,
)
from facial_recog.models.anonymizer.guidance import build_guidance
from facial_recog.models.anonymizer.protocol import (
    build_cgan_generator,
    configured_contract,
    render_cgan,
    uses_spatial_au,
    verify_guided_checkpoint,
)
from facial_recog.trainers.cgan import ADA_STATE_VERSION, ADA_STATISTIC_DEFINITION
from facial_recog.trainers.cgan_diagnostics import EpochDiagnosticGate

CONFIGS = {
    "v4": "configs/anonymizer/cgan_alpha_v4_au.yaml",
    "v5": "configs/anonymizer/cgan_alpha_v5_au_conditioned.yaml",
    "v6": "configs/anonymizer/cgan_alpha_v6_contour_decay.yaml",
    "v7": "configs/anonymizer/cgan_alpha_v7_spatial_au.yaml",
    "v8": "configs/anonymizer/cgan_alpha_v8_capacity64.yaml",
    "full_rgb": "configs/anonymizer/cgan_full_rgb_input.yaml",
    "gated_skips": "configs/anonymizer/cgan_full_rgb_gated_skips.yaml",
    "structure_rgb": "configs/anonymizer/cgan_structure_rgb_bottleneck.yaml",
    "expression_scale": "configs/anonymizer/cgan_expression_scale.yaml",
    "expression_balance": "configs/anonymizer/cgan_expression_balance.yaml",
    "expression_fidelity": "configs/anonymizer/cgan_expression_fidelity.yaml",
    "expression_privacy": "configs/anonymizer/cgan_expression_privacy.yaml",
    "expression_glint": "configs/anonymizer/cgan_expression_glint.yaml",
    "expression_adversarial": "configs/anonymizer/cgan_expression_adversarial.yaml",
    "expression_contour": "configs/anonymizer/cgan_expression_contour.yaml",
    "expression_deep_discriminator": "configs/anonymizer/cgan_expression_deep_discriminator.yaml",
}
EXPRESSION_VARIANTS = tuple(key for key in CONFIGS if key.startswith("expression_"))
EXPRESSION_COMPARISONS = {key.replace("_", "-"): key for key in EXPRESSION_VARIANTS}
VAL_CURVE = tuple(i / 10 for i in range(11))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def finite_tree(value, location="root") -> None:
    if isinstance(value, torch.Tensor):
        require(bool(torch.isfinite(value).all()), f"Nonfinite tensor: {location}")
    elif isinstance(value, float):
        require(math.isfinite(value), f"Nonfinite metric: {location}")
    elif isinstance(value, dict):
        for key, child in value.items():
            finite_tree(child, f"{location}/{key}")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            finite_tree(child, f"{location}/{index}")


def model_contract(config):
    return configured_contract(config)


def verify_expression_trial(reference, candidate, variant):
    """Restrict each trial to its stated differences from the initial scale run."""
    require(variant in EXPRESSION_VARIANTS[1:], "Unknown expression trial")
    require(reference["losses"]["au_weight"] == 8.0, "Original AU weight changed")
    expected = {
        **reference,
        "experiment": "M2-Core-1-cGAN-" + variant.replace("_", "-"),
        "losses": {**reference["losses"], "au_weight": 24.0},
        "output": {
            **reference["output"],
            "checkpoint_dir": f"checkpoints/anonymizer/cgan_{variant}",
            "inference_root": f"outputs/anonymized_cgan_{variant}",
        },
    }
    original_gan_weight = variant in {"expression_adversarial", "expression_contour"}
    stronger_glint = original_gan_weight or variant == "expression_glint"
    per_image_push = stronger_glint or variant == "expression_privacy"
    if per_image_push or variant in {"expression_fidelity", "expression_deep_discriminator"}:
        expected["model"] = {**reference["model"], "discriminator_layers": 5}
    if per_image_push or variant == "expression_fidelity":
        expected["guidance"] = dict(reference["guidance"])
        if variant != "expression_contour":
            expected["guidance"]["eye_mouth_weight"] = 2.5
        expected["losses"]["adversarial_weight"] = 1.0 if original_gan_weight else 2.0
    if per_image_push:
        expected["losses"].update(push_mode="condition_cosine", push_weight=4.0)
    if stronger_glint:
        expected["guidance"].update(privacy_weight=16.0, privacy_power=3.5)
    trial = {
        "expression_balance": "AU weight ablation",
        "expression_fidelity": "fidelity trial",
        "expression_privacy": "privacy trial",
        "expression_glint": "Glint trial",
        "expression_adversarial": "adversarial weight trial",
        "expression_contour": "eye/mouth loss ablation",
        "expression_deep_discriminator": "discriminator depth ablation",
    }
    require(candidate == expected, f"Unexpected change in the {trial[variant]}")


def verify_training_setup(configs):
    for variant in EXPRESSION_VARIANTS:
        if variant not in configs:
            continue
        base, candidate = configs["v8"], configs[variant]
        if variant != "expression_scale":
            reference = load_runtime_config(
                Path(__file__).resolve().parents[2] / CONFIGS["expression_scale"], "cgan"
            )
            verify_expression_trial(reference, candidate, variant)
            # Validate the shared settings of the original scale run against v8.
            candidate = reference
        require(candidate.keys() == base.keys() | {"guidance"}, "Expression fields differ")
        for key in base.keys() - {"experiment", "model", "training", "output"}:
            require(base[key] == candidate[key], f"Expression comparison differs: {key}")
        require(candidate["model"] == {
            **base["model"], "generator": "conditional_unet_expression_scale",
        }, "Unexpected expression model settings")
        require(candidate["training"] == {
            **base["training"], "epochs": 40, "selection_metric": "non_adv_total",
        }, "Unexpected expression training budget or selection metric")
        for key in ("alphas", "png_compress_level"):
            require(candidate["output"][key] == base["output"][key],
                    f"Expression output differs: {key}")
        for key in ("checkpoint_dir", "inference_root"):
            require(len({cfg["output"][key] for cfg in configs.values()}) == len(configs),
                    f"Expression output must be isolated: {key}")
    if "v6" in configs and "structure_rgb" in configs:
        base, candidate = configs["v6"], configs["structure_rgb"]
        require(base.keys() == candidate.keys(), "Structure comparison fields differ")
        for key in base:
            if key not in {"experiment", "model", "training", "losses", "output"}:
                require(base[key] == candidate[key], f"Structure comparison setup differs: {key}")
        require(candidate["model"] == {
            **base["model"], "generator": "conditional_unet_structure_rgb_au",
            "rgb_input": "full_rgb", "rgb_semantic_channels": 16,
        }, "Uncontrolled model change in structure comparison")
        require(candidate["training"] == {
            **base["training"], "selection_metric": "non_adv_total",
            "diagnostic_gate": {
                "epoch": 3, "baseline_config": CONFIGS["v6"],
                "max_mid_source_cosine": .85, "max_high_au_ratio": 1.10,
            },
        }, "Uncontrolled training change in structure comparison")
        expected_losses = {k: v for k, v in base["losses"].items() if k != "expression_decay"}
        expected_losses.update(expression_scope="alpha_zero", push_mode="continuous_linear")
        require(candidate["losses"] == expected_losses, "Uncontrolled loss change")
        require(base["output"].keys() == candidate["output"].keys(), "Output fields differ")
        for key, value in base["output"].items():
            if key not in {"checkpoint_dir", "inference_root"}:
                require(value == candidate["output"][key], f"Uncontrolled output change: {key}")
    for base_key, candidate_key, change in (
        ("v6", "full_rgb", {"rgb_input": "full_rgb"}),
        ("full_rgb", "gated_skips", {"skip_gate": "alpha_inner_face"}),
    ):
        if base_key not in configs or candidate_key not in configs:
            continue
        base, candidate = configs[base_key], configs[candidate_key]
        require(base.keys() == candidate.keys(), "Input comparison configuration fields differ")
        for key in base:
            if key not in {"experiment", "model", "output"}:
                require(base[key] == candidate[key], f"Input comparison setup differs: {key}")
        require(
            candidate["model"] == {**base["model"], **change},
            "Uncontrolled model change in RGB input comparison",
        )
        require(base["output"].keys() == candidate["output"].keys(), "Output fields differ")
        for key, value in base["output"].items():
            if key not in {"checkpoint_dir", "inference_root"}:
                require(value == candidate["output"][key], f"Uncontrolled output change: {key}")
    if "v5" in configs and "v6" in configs:
        base, candidate = configs["v5"], configs["v6"]
        for key in base:
            if key not in {"experiment", "losses", "output"}:
                require(base[key] == candidate[key], f"v5/v6 training setup differs: {key}")
        for key, value in base["losses"].items():
            if key != "expression_scope":
                require(value == candidate["losses"][key], f"Uncontrolled loss change: {key}")
    if "v6" in configs and "v7" in configs:
        base, candidate = configs["v6"], configs["v7"]
        require(base.keys() == candidate.keys(), "v6/v7 configuration fields differ")
        for key in base:
            if key not in {"experiment", "model", "output"}:
                require(base[key] == candidate[key], f"v6/v7 training setup differs: {key}")
        require(base["model"].keys() == candidate["model"].keys(), "Model fields differ")
        for key, value in base["model"].items():
            if key != "generator":
                require(value == candidate["model"][key], f"Uncontrolled model change: {key}")
    if "v6" in configs and "v8" in configs:
        base, candidate = configs["v6"], configs["v8"]
        require(base.keys() == candidate.keys(), "v6/v8 configuration fields differ")
        for key in base:
            if key not in {"experiment", "model", "output"}:
                require(base[key] == candidate[key], f"v6/v8 training setup differs: {key}")
        require(base["model"].keys() == candidate["model"].keys(), "Model fields differ")
        require(base["model"]["generator_base_channels"] == 32, "Baseline width differs")
        for key, value in base["model"].items():
            expected = 64 if key == "generator_base_channels" else value
            require(candidate["model"][key] == expected, f"Uncontrolled model change: {key}")
        require(base["output"].keys() == candidate["output"].keys(), "Output fields differ")
        for key, value in base["output"].items():
            if key not in {"checkpoint_dir", "inference_root"}:
                require(value == candidate["output"][key], f"Uncontrolled output change: {key}")



def selected_history_row(config, history):
    """Verify the running selector, including ties, without consulting dynamic D loss."""
    metric = config["training"].get("selection_metric", "total")
    require(metric in {"total", "non_adv_total"}, "Unsupported selection metric")
    running_best = float("inf")
    for row in history:
        value = row["validation"][metric]
        require(math.isfinite(value), "Nonfinite selection metric")
        running_best = min(running_best, value)
        require(row["best_validation_loss"] == running_best, "History best mismatch")
        if metric != "total":
            require(row.get("selection_metric") == metric, "History selection metric mismatch")
            require(row.get("selection_value") == value, "History selection value mismatch")
    return metric, min(history, key=lambda row: row["validation"][metric])


def audit_staged_run(root, config, history, start, run_root):
    """Prove epoch 3 was paused, passed, reported and resumed from its preserved state."""
    gate = EpochDiagnosticGate.from_config(root, config)
    expected = gate.evaluate(history)
    require(expected["passed"], "Diagnostic gate did not pass")
    directory = root / config["output"]["checkpoint_dir"]
    saved = json.loads((directory / "diagnostic_gate.json").read_text())
    require({k: saved[k] for k in expected} == expected, "Saved diagnostic evidence differs")
    require(json.loads((run_root / "diagnostic_gate.json").read_text()) == saved,
            "Reported diagnostic evidence differs")
    paused = json.loads((run_root / "process_exit.json").read_text())
    require(paused["exit_code"] == 0 and paused["status"] == "paused_gate_pass",
            "Missing successful diagnostic pause")
    resumed = json.loads((run_root / "continuation_start.json").read_text())
    checkpoint = directory / f"diagnostic_epoch_{gate.epoch:03d}.pt"
    require(resumed["resume_checkpoint"] == str(checkpoint.relative_to(root)),
            "Unexpected resume checkpoint")
    require(resumed["resume_sha256"] == saved["checkpoints"][checkpoint.name] == sha256(checkpoint),
            "Diagnostic checkpoint changed before continuation")
    require(resumed["resume_epoch"] == gate.epoch and resumed["target_epoch"] == 30
            and resumed["scheduler_T_max"] == 30, "Continuation budget mismatch")
    require(resumed["gate_reported_to_user_before_continuing"] is True,
            "Missing gate reporting record")
    require(resumed["training_commit"] == start["training_commit"],
            "Continuation training commit changed")
    ended = json.loads((run_root / "continuation_exit.json").read_text())
    require(ended["exit_code"] == 0 and ended["status"] == "completed",
            "Continuation did not complete")
    return {"diagnostic_gate": saved, "diagnostic_pause": paused,
            "continuation_start": resumed, "process_exit": ended}


def verify_guidance_loss(metrics, settings, alpha=None):
    expected = (
        settings["distillation_weight"] * metrics["emotion_kl"]
        + settings["privacy_weight"] * metrics["glint_push"]
        + settings["recovery_weight"] * metrics["glint_recovery"]
    )
    require(("eye_mouth" in metrics) == ("eye_mouth_weight" in settings),
            "Eye/mouth supervision contract mismatch")
    if "eye_mouth_weight" in settings:
        require(0 <= metrics["eye_mouth"] <= 2, "Invalid eye/mouth error")
        expected += settings["eye_mouth_weight"] * metrics["eye_mouth"]
    require(math.isclose(expected, metrics["guidance_weighted"], abs_tol=1e-5),
            "Guidance loss mismatch")
    if alpha is not None:
        floor = settings["privacy_margin"]
        bound = floor + (1 - floor) * (1 - alpha) ** settings["privacy_power"]
        require(math.isclose(metrics["glint_bound"], bound, abs_tol=1e-6),
                "Glint bound mismatch")
        inactive = "glint_push" if alpha == 0 else "glint_recovery"
        require(metrics[inactive] == 0, "Glint objective active at wrong alpha")
    return expected


def verify_condition_push(metrics, alpha=None):
    """Check the recorded hinge against its per-image reduction and source cosine."""
    bound = metrics["push_upper_bound"]
    fraction = metrics["push_violation_fraction"]
    push = metrics["push"]
    require(0 <= bound <= 1 and 0 <= fraction <= 1, "Invalid condition push statistics")
    # Each excess is at most one and inactive images contribute zero to the mean.
    require(0 <= push <= fraction + 1e-6, "Invalid condition push reduction")
    if alpha == 0:
        require(push == fraction == 0 and math.isclose(bound, 1.0, abs_tol=1e-6),
                "Condition push must be inactive at zero")
    elif alpha is not None:
        require(push + 1e-6 >= metrics["source_cosine"] - bound,
                "Condition push below mean excess")


def audit(root, configs, teacher, report_root):
    report = {"verification_commit": git_commit(root), "versions": {}}
    verify_training_setup(configs)
    for version, config in configs.items():
        directory = root / config["output"]["checkpoint_dir"]
        history = json.loads((directory / "history.json").read_text())
        epochs = config["training"]["epochs"]
        batch_size = config["training"]["batch_size"]
        steps = 25441 // batch_size
        require([h["epoch"] for h in history] == list(range(1, epochs + 1)), "Incomplete history")
        finite_tree(history)
        selection_metric, best = selected_history_row(config, history)
        gate = (EpochDiagnosticGate.from_config(root, config)
                if config["training"].get("diagnostic_gate") else None)
        for row in history:
            require(row["train"]["samples"] == steps * batch_size, "Train sample mismatch")
            val = row["validation"]
            if config.get("evaluation") is not None:
                require(
                    val["source_samples"] == 1500 and val["samples"] == 4500,
                    "Paired Val count mismatch",
                )
                require(set(val["by_alpha"]) == {"0.0", "0.5", "1.0"}, "Missing Val alpha")
                require(
                    all(v["samples"] == 1500 for v in val["by_alpha"].values()),
                    "Per-alpha count mismatch",
                )
                for alpha in ("0.5", "1.0"):
                    if config["losses"]["expression_scope"] == "alpha_zero":
                        require(val["by_alpha"][alpha]["expression"] == 0, "Contour gate failed")
                    require(val["by_alpha"][alpha]["reconstruction"] == 0, "Rec gate failed")
                if config["losses"]["expression_scope"] == "alpha_decay":
                    decay = config["losses"]["expression_decay"]
                    for alpha, metrics in val["by_alpha"].items():
                        weight = (
                            decay["minimum_weight"]
                            + (config["losses"]["expression_weight"] - decay["minimum_weight"])
                            * (1 - float(alpha)) ** decay["power"]
                        )
                        require(
                            math.isclose(metrics["expression_weight_mean"], weight, abs_tol=1e-6),
                            "Effective contour coefficient mismatch",
                        )
                        require(
                            math.isclose(
                                metrics["expression_weighted"],
                                metrics["expression"] * weight,
                                abs_tol=1e-6,
                            ),
                            "Contour normalization mismatch",
                        )
                        require(metrics["expression_weighted"] > 0, "Missing contour supervision")
                for level, metrics in [(None, row["train"]), *val["by_alpha"].items()]:
                    weights = config["losses"]
                    guidance = 0.0
                    if weights.get("push_mode") == "condition_cosine":
                        verify_condition_push(metrics, None if level is None else float(level))
                    if "guidance" in config:
                        guidance = verify_guidance_loss(
                            metrics, config["guidance"], None if level is None else float(level)
                        )
                    total = sum(
                        metrics[key] * weights[key + "_weight"]
                        for key in ("adversarial", "identity", "reconstruction", "push", "au")
                    ) + metrics.get(
                        "expression_weighted", metrics["expression"] * weights["expression_weight"]
                    ) + guidance
                    require(
                        math.isclose(total, metrics["total"], abs_tol=1e-5), "Loss total mismatch"
                    )
                    if selection_metric == "non_adv_total":
                        non_adv = sum(
                            metrics[k] * weights[k + "_weight"]
                            for k in ("identity", "reconstruction", "push", "au")
                        ) + metrics["expression_weighted"] + guidance
                        require(math.isclose(non_adv, metrics["non_adv_total"], abs_tol=1e-5),
                                "Non-adversarial loss mismatch")
                mean_keys = ["total", "au", "au_weighted", "target_cosine"]
                if selection_metric == "non_adv_total":
                    mean_keys.append("non_adv_total")
                for key in mean_keys:
                    expected = sum(v[key] for v in val["by_alpha"].values()) / 3
                    require(math.isclose(val[key], expected, abs_tol=1e-9), "Val mean mismatch")
            else:
                require(val["samples"] == 1500, "Legacy Val count mismatch")
        checkpoints = {}
        for name, epoch in (("best", best["epoch"]), ("last", epochs)):
            path = directory / f"{name}.pt"
            state = torch.load(path, map_location="cpu", weights_only=False)
            finite_tree(state)
            require(
                state["epoch"] == epoch and state["global_step"] == epoch * steps,
                "Checkpoint epoch/step mismatch",
            )
            require(
                state["best_validation_loss"] == best["validation"][selection_metric],
                "Checkpoint best mismatch",
            )
            require(
                state.get("conditioning_contract") == model_contract(config),
                "Condition contract mismatch",
            )
            require(state.get("selection_metric", "total") == selection_metric,
                    "Checkpoint selection metric mismatch")
            require(state.get("diagnostic_gate") == (gate.contract if gate else None),
                    "Checkpoint diagnostic gate mismatch")
            expected_au = {**teacher.metadata, "weight": float(config["losses"]["au_weight"])}
            require(state["au_supervision"] == expected_au, "AU contract mismatch")
            require(state["ada_state_version"] == ADA_STATE_VERSION, "ADA version mismatch")
            require(
                state["ada_statistic_definition"] == ADA_STATISTIC_DEFINITION,
                "ADA statistic mismatch",
            )
            require(
                state["metadata"]["train_samples"] == 25441
                and state["metadata"]["validation_samples"] == 1500,
                "Metadata count mismatch",
            )
            require(0 <= state["ada_probability"] <= 1, "Invalid ADA probability")
            if "guidance" in config:
                verify_guided_checkpoint(
                    state, config["experiment"], config["losses"]["adversarial_weight"]
                )
                build_cgan_generator(config).load_state_dict(state["generator"], strict=True)
                PatchDiscriminator(
                    config["model"]["discriminator_base_channels"],
                    config["model"]["discriminator_layers"],
                ).load_state_dict(state["discriminator"], strict=True)
                for network in ("generator", "discriminator"):
                    scheduler = state[network + "_scheduler"]
                    require(scheduler["last_epoch"] == epoch and scheduler["T_max"] == epochs,
                            "Scheduler epoch or training budget differs")
                    adam = state[network + "_optimizer"]["state"]
                    require({int(s["step"]) for s in adam.values()} == {epoch * steps},
                            "Adam update count differs")
            checkpoints[name] = {
                "epoch": epoch,
                "global_step": state["global_step"],
                "sha256": sha256(path),
                "ada_probability": state["ada_probability"],
                "conditioning_contract": state.get("conditioning_contract"),
                "au_supervision": state["au_supervision"],
            }
            del state
        report["versions"][version] = {
            "config_sha256": sha256(root / CONFIGS[version]),
            "history_sha256": sha256(directory / "history.json"),
            "epochs": len(history),
            "selection_metric": selection_metric,
            "best": best,
            "last": history[-1],
            "train_seconds": sum(h["train"]["seconds"] for h in history),
            "validation_seconds": sum(h["validation"]["seconds"] for h in history),
            "checkpoints": checkpoints,
        }
        if version in {"v6", "v7", "v8", "full_rgb", "gated_skips", "structure_rgb",
                       *EXPRESSION_VARIANTS}:
            run_name = {
                "full_rgb": "full_rgb_input", "gated_skips": "full_rgb_gated_skips",
                "structure_rgb": "structure_rgb_bottleneck",
            }.get(version, version)
            run_root = root / f"outputs/reports/validation/cgan_{run_name}_training"
            start = json.loads((run_root / "training_start.json").read_text())
            if gate:
                staged = audit_staged_run(root, config, history, start, run_root)
                report["versions"][version].update(staged)
                ended = staged["process_exit"]
            else:
                ended = json.loads((run_root / "process_exit.json").read_text())
                require(ended["exit_code"] == 0 and ended["status"] == "completed",
                        "Training failed")
            require(
                start["config_sha256"] == sha256(root / CONFIGS[version]), "Training config changed"
            )
            require(start["config"] == config and start["from_scratch"], "Training setup mismatch")
            report["versions"][version]["training_start"] = start
            report["versions"][version]["process_exit"] = ended
        print(f"AUDIT_OK {version} best={best['epoch']} last={epochs} steps={steps * epochs}",
              flush=True)
    write_json(report_root / "training_completion.json", report)
    return report


def git_commit(root):
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def au_comparisons(arrays, runs, alphas):
    """All checkpoint pairs, preserving the historical two-run report format."""
    comparisons = {}
    for baseline_label, candidate_label in combinations(runs, 2):
        paired = {}
        for alpha in alphas:
            name = _alpha_name(alpha)
            base = arrays[f"{baseline_label}_{name}_error"]
            new = arrays[f"{candidate_label}_{name}_error"]
            require(base.shape == new.shape, "AU comparison shapes differ")
            delta = new.mean(axis=1) - base.mean(axis=1)
            paired[name] = {
                "relative_mae_reduction": float(1 - new.mean() / base.mean()),
                "mean_paired_mae_delta": float(delta.mean()),
                "samples_with_lower_mae_rate": float((delta < 0).mean()),
            }
        comparisons[f"{baseline_label}_vs_{candidate_label}"] = paired
    return next(iter(comparisons.values())) if len(runs) == 2 else comparisons


@torch.inference_mode()
def generate(args, root, configs, teacher, audit_report, runs):
    config = next(iter(configs.values()))
    guided = next((c for c in configs.values() if "guidance" in c), {})
    for settings in configs.values():
        for key in ("aux_identity", "aux_au", "composition", "precision"):
            require(settings[key] == config[key], f"Unpaired setting: {key}")
        require(settings["data"]["canvas_size"] == config["data"]["canvas_size"], "Canvas mismatch")
        require(settings["output"]["alphas"] == config["output"]["alphas"], "Alpha mismatch")
    output = root / args.output_root
    report_root = root / args.report_root
    require(not output.exists(), f"Refusing to overwrite paired output: {output}")
    seed_everything(config["seed"])
    device = torch.device(args.device)
    teacher = teacher.to(device).eval()
    pins = load_runtime_config(root / "configs/data.yaml", "data")["pins"]
    composition = config["composition"]
    aux = config["aux_identity"]
    dataset = AnonymizationDataset(
        root / pins["root"],
        root / pins["manifest"],
        args.split,
        geometry_root=root / "data/processed/pins/geometry",
        canvas_size=tuple(config["data"]["canvas_size"]),
        auxiliary_input_size=aux["input_size"][0],
        augment=False,
        horizontal_flip_probability=0,
        mask_feather_radius=composition["mask_feather_radius"],
        contour_dilation=composition["contour_dilation"],
        include_au_geometry=True,
        include_au_regions=any(uses_spatial_au(settings) for settings in configs.values()),
        include_expression_guidance=bool(guided),
        missing_geometry="skip",
        limit=args.limit,
    )
    if args.limit is None:
        require(
            len(dataset) == {"test": 2585, "val": 2604}[args.split]
            and dataset.missing_geometry_count == {"test": 6, "val": 12}[args.split],
            f"Pins common {args.split} subset changed",
        )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )
    encoder = AuxiliaryFaceEncoder(pretrained=aux["weights"], input_size=aux["input_size"][0])
    encoder = encoder.to(device).eval()
    guidance = build_guidance(guided, root, device, training=False)
    calibration_path = root / aux["calibration_path"]
    calibration = _load_calibration(calibration_path)
    prototypes = calibration["prototypes"].to(device)
    centers = F.normalize(prototypes.float(), dim=1)
    models = {}
    for label, (version, checkpoint_name) in runs.items():
        settings = configs[version]
        model = build_cgan_generator(settings).to(device)
        checkpoint_path = root / settings["output"]["checkpoint_dir"] / f"{checkpoint_name}.pt"
        expected = audit_report["versions"][version]["checkpoints"][checkpoint_name]
        require(sha256(checkpoint_path) == expected["sha256"], "Checkpoint changed after audit")
        state = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
        require(state["epoch"] == expected["epoch"], "Loaded checkpoint epoch mismatch")
        model.load_state_dict(state["generator"], strict=True)
        models[label] = model.eval()
        del state
    alphas = [float(a) for a in config["output"]["alphas"]]
    if getattr(args, "val_curve", False):
        # The checkpoint's three training/selection levels remain unchanged.
        require(args.split == "val" and alphas == [0, 0.5, 1], "Invalid Val curve protocol")
        alphas = list(VAL_CURVE)
    items = {(label, a): [] for label in runs for a in alphas}
    predictions = {key: [] for key in items}
    paths, assignments, source_parts, proxy_parts, target_parts = [], [], [], [], []
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[config["precision"]]
    for raw in loader:
        batch_paths = list(raw["path"])
        batch = {
            key: value.to(device) for key, value in raw.items() if isinstance(value, torch.Tensor)
        }
        with torch.amp.autocast(
            device_type=device.type, dtype=dtype, enabled=device.type == "cuda"
        ):
            source = encoder(batch["image"], batch["aux_theta"])
            proxy = select_path_proxy_embeddings(
                source,
                prototypes,
                calibration["proxy_maximum_similarity"],
                batch_paths,
                config["evaluation"]["proxy_seed"],
            )
            target = teacher(batch["image"], batch["au_quad"])
            if guidance is not None:
                guidance.prepare(batch)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            indices = (proxy.float() @ centers.T).argmax(dim=1)
        require(torch.equal(proxy, centers[indices]), "Proxy index reconstruction mismatch")
        ids = indices.cpu().tolist()
        paths.extend(batch_paths)
        assignments.extend(ids)
        source_parts.append(source.float().cpu().numpy())
        proxy_parts.append(proxy.cpu().numpy())
        target_parts.append(target.cpu().numpy())
        for alpha in alphas:
            with torch.amp.autocast(
                device_type=device.type, dtype=dtype, enabled=device.type == "cuda"
            ):
                alpha_tensor = batch["image"].new_full((len(source),), alpha)
                condition = spherical_interpolate(source, proxy, alpha_tensor)
            # One condition tensor, reused unmodified by every G at this alpha.
            for version, model in models.items():
                if device.type == "cuda":
                    torch.cuda.synchronize()
                start = time.perf_counter()
                with torch.amp.autocast(
                    device_type=device.type, dtype=dtype, enabled=device.type == "cuda"
                ):
                    final = render_cgan(
                        model,
                        batch,
                        condition,
                        align_color=composition["align_color"],
                        au_condition=target if model.au_dim else None,
                        alpha=alpha_tensor,
                    )
                finite_tree(final, "generated_pixels")
                if device.type == "cuda":
                    torch.cuda.synchronize()
                latency = (time.perf_counter() - start) * 1000 / len(source)
                pixels = final.clamp(0, 1).mul(255).round().byte().cpu().permute(0, 2, 3, 1)
                restored = []
                for path, index, image in zip(batch_paths, ids, pixels.numpy(), strict=True):
                    relative = Path(path).with_suffix(".png")
                    destination = output / version / _alpha_name(alpha) / relative
                    save_png(image, destination, compress_level=3)
                    with Image.open(destination) as saved:
                        require(
                            saved.format == "PNG" and saved.size == (256, 256),
                            "Invalid output image",
                        )
                        reloaded = np.asarray(saved.convert("RGB")).copy()
                    require(np.array_equal(image, reloaded), "PNG pixel mismatch")
                    restored.append(torch.from_numpy(reloaded).permute(2, 0, 1))
                    items[version, alpha].append(
                        {
                            "input": path,
                            "output": relative.as_posix(),
                            "status": "ok",
                            "mask_source": "cached_inner_face_mask",
                            "proxy_index": index,
                            "latency_ms": latency,
                        }
                    )
                saved_tensor = torch.stack(restored).to(device).float().div_(255)
                prediction = teacher(saved_tensor, batch["au_quad"])
                finite_tree(prediction, "generated_AU")
                predictions[version, alpha].append(prediction.cpu().numpy())
        print(f"PAIRED_GENERATION {len(paths)}/{len(dataset)}", flush=True)
    require(len(paths) == len(set(paths)) == len(dataset), "Duplicated/missing samples")
    target = np.concatenate(target_parts)
    report_root.mkdir(parents=True, exist_ok=True)
    pairing = {
        "protocol": "shared_tensor_path_proxy_v1",
        "proxy_seed": config["evaluation"]["proxy_seed"],
        "samples": len(paths),
        "calibration_sha256": sha256(calibration_path),
        "source_manifest_sha256": sha256(root / pins["manifest"]),
        "sample_order_sha256": hashlib.sha256("\n".join(paths).encode()).hexdigest(),
        "maximum_similarity": calibration["proxy_maximum_similarity"],
        "items": [{"input": p, "proxy_index": i} for p, i in zip(paths, assignments, strict=True)],
    }
    if args.split == "val":
        pairing["split"] = "val"
    pairing_path = report_root / "proxy_pairing.json"
    write_json(pairing_path, pairing)
    arrays = {
        "paths": np.asarray(paths),
        "proxy_indices": np.asarray(assignments),
        "source_embeddings": np.concatenate(source_parts),
        "proxy_embeddings": np.concatenate(proxy_parts),
        "target_au": target,
    }
    summary = {
        "split": args.split,
        "scope": "same-teacher raw AU consistency on reloaded PNGs; not AU ground truth",
        "verification_commit": git_commit(root),
        "samples": len(paths),
        "teacher": teacher.metadata,
        "au_order": list(AU_ORDER),
        "target_range": [float(target.min()), float(target.max())],
        "proxy_pairing_sha256": sha256(pairing_path),
        "runs": {},
        "comparisons": {},
        "comparison_runs": {
            label: {"version": v, "checkpoint": c} for label, (v, c) in runs.items()
        },
    }
    for (version, alpha), run_items in items.items():
        key = version + "_" + _alpha_name(alpha)
        prediction = np.concatenate(predictions[version, alpha])
        errors = np.abs(prediction - target)
        arrays[key + "_prediction"] = prediction
        arrays[key + "_error"] = errors
        config_version, checkpoint_name = runs[version]
        settings = configs[config_version]
        checkpoint = audit_report["versions"][config_version]["checkpoints"][checkpoint_name]
        manifest = {
            "schema_version": 2,
            "method": "cgan",
            "strength": alpha,
            "alpha": alpha,
            "checkpoint_epoch": checkpoint["epoch"],
            "checkpoint_sha256": checkpoint["sha256"],
            "checkpoint": str(
                root / settings["output"]["checkpoint_dir"] / f"{checkpoint_name}.pt"
            ),
            "conditioning_contract": model_contract(settings),
            "evaluation_override": pairing["protocol"],
            "proxy_pairing": str(pairing_path),
            "proxy_pairing_sha256": sha256(pairing_path),
            "au_condition_teacher": teacher.metadata if models[version].au_dim else None,
            "coordinate_space": "geometry_canvas",
            "canvas_size": [256, 256],
            "split": args.split,
            "selected_count": len(dataset),
            "count": len(run_items),
            "skipped_missing_geometry": dataset.missing_geometry_count,
            "image_format": "png",
            "lossless": True,
            "mean_latency_ms": sum(i["latency_ms"] for i in run_items) / len(run_items),
            "latency_scope": "generator and composition only; diagnostic, not full inference",
            "items": run_items,
        }
        write_json(output / version / _alpha_name(alpha) / "manifest.json", manifest)
        summary["runs"][key] = {
            "raw_au_mae": float(errors.mean()),
            "per_au_mae": errors.mean(axis=0).tolist(),
        }
    summary["comparisons"] = au_comparisons(arrays, runs, alphas)
    np.savez_compressed(report_root / "paired_predictions.npz", **arrays)
    summary["arrays_sha256"] = sha256(report_root / "paired_predictions.npz")
    write_json(report_root / "pins_au_comparison.json", summary)
    print("PAIRED_COMPLETE", json.dumps(summary["comparisons"]), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=".")
    parser.add_argument(
        "--comparison",
        choices=(
            "v4-v5", "v5-best-last", "v5-v6", "v6-v7", "v6-v8", "full-rgb-input", "gated-skips",
            "structure-rgb", *EXPRESSION_COMPARISONS,
        ),
        default="v4-v5",
    )
    parser.add_argument("--split", choices=("val", "test"))
    parser.add_argument("--val-curve", action="store_true", help="Evaluate 11 levels on Val only")
    parser.add_argument("--output-root")
    parser.add_argument("--report-root")
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args(argv)
    if args.comparison in EXPRESSION_COMPARISONS and args.split is None:
        parser.error("--split is required for expression comparisons")
    if args.val_curve and (args.split != "val" or args.comparison not in EXPRESSION_COMPARISONS):
        parser.error("--val-curve requires an expression comparison and --split val")
    args.split = args.split or "test"
    if args.comparison in EXPRESSION_COMPARISONS:
        variant = EXPRESSION_COMPARISONS[args.comparison]
        runs = {f"{v}_best": (v, "best") for v in ("v6", "v8", variant)}
        directory = f"cgan_{variant}_" + ("curve" if args.val_curve else "paired")
    elif args.comparison == "structure-rgb":
        runs = {
            f"{version}_{name}": (version, name)
            for version in ("v6", "structure_rgb") for name in ("best", "last")
        }
        directory = "cgan_structure_rgb_bottleneck_paired"
    elif args.comparison == "gated-skips":
        runs = {
            f"{version}_{name}": (version, name)
            for version in ("full_rgb", "gated_skips")
            for name in ("best", "last")
        }
        directory = "cgan_full_rgb_gated_skips_paired"
    elif args.comparison == "full-rgb-input":
        runs = {
            f"{label}_{name}": (version, name)
            for label, version in (("masked_rgb", "v6"), ("full_rgb", "full_rgb"))
            for name in ("best", "last")
        }
        directory = "cgan_full_rgb_input_paired"
    elif args.comparison == "v4-v5":
        runs = {"v4": ("v4", "best"), "v5": ("v5", "best")}
        directory = "cgan_v4_v5_paired"
    elif args.comparison == "v5-best-last":
        runs = {"best": ("v5", "best"), "last": ("v5", "last")}
        directory = "cgan_v5_best_last"
    else:
        runs = {
            f"{version}_{name}": (version, name)
            for version in args.comparison.split("-")
            for name in ("best", "last")
        }
        directory = "cgan_" + args.comparison.replace("-", "_") + "_paired"
    if args.split == "val":
        directory += "_val"
    args.output_root = args.output_root or f"outputs/anonymized_{directory}"
    args.report_root = args.report_root or f"outputs/reports/validation/{directory}"
    root = Path(args.project_root).resolve()
    if args.comparison in EXPRESSION_COMPARISONS:
        require(not (root / args.report_root).exists(), "Expression report already exists")
        require(not (root / args.output_root).exists(), "Expression output already exists")
    torch.set_num_threads(8)
    versions = {version for version, _ in runs.values()}
    configs = {
        key: load_runtime_config(root / value, "cgan")
        for key, value in CONFIGS.items()
        if key in versions
    }
    au = next(iter(configs.values()))["aux_au"]
    teacher = LibreFaceAUTeacher(root / au["checkpoint"], au["checkpoint_sha256"])
    result = audit(root, configs, teacher, root / args.report_root)
    if not args.audit_only:
        generate(args, root, configs, teacher, result, runs)


if __name__ == "__main__":
    main()
