"""Run from the repository root with python -m scripts.eval.cgan_expression_scale.

Use the original v6 joint protocol as the template. Generated runtime YAML and
per-image arrays stay with their own split, outside the repository history.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

from facial_recog.cli import benchmark_anonymizers, eval_joint, eval_quality, generate_cgan
from facial_recog.core.config import load_runtime_config
from facial_recog.core.utils import write_json
from facial_recog.datasets.manifest import write_manifest
from facial_recog.evaluation.external_metrics import cluster_interval
from facial_recog.evaluation.external_models import CLASSES
from facial_recog.evaluation.utility import expression_consistency
from scripts.eval import compare_cgan_v4_v5 as paired
from scripts.eval.external.paired_audit import interval, macro_draws

DEFAULT = "expression_scale"
RUNS = ("cgan_alpha0", "cgan_alpha0p5", "cgan_alpha1")
LEVELS = (0.0, 0.5, 1.0)
PINS_COUNTS = {"val": (2604, 12), "test": (2585, 6)}
# Checkpoints frozen before this experiment, recorded in m3_external_v2/assets.json.
FROZEN = {
    "identity": "694cf592e0217ab2198f91de3614bc7ced5856f90345fa828a704ec8712ec5cc",
    "expression": "9c2bb4d17094ad5e2692d1f64df4c8ee10150dc922dfcbd3b3a13e7e168625de",
}
HISTORY = {
    "val": Path("outputs/reports/val/cgan_paired"),
    "test": Path("outputs/reports/validation/cgan_v6_v8_paired"),
}
TEMPLATE = {
    "val": Path("configs/eval/joint_val_v6_best.yaml"),
    "test": Path("configs/eval/joint_cgan_v6_best_paired_v6_v8.yaml"),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_config(folder, name, config, kind):
    filename = folder / f"{name}.yaml"
    folder.mkdir(parents=True, exist_ok=True)
    for dest in config["output"].values():
        if Path(dest).exists():
            raise FileExistsError(dest)
    with filename.open("x", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    if load_runtime_config(filename, kind) != config:
        raise ValueError("Runtime configuration differs after serialization")
    return str(filename)


def labels_for(variant=DEFAULT):
    if variant not in paired.EXPRESSION_VARIANTS:
        raise ValueError("Unknown expression variant")
    return "v6_best", "v8_best", variant + "_best"


def level_names(split, curve):
    if curve and split != "val":
        raise ValueError("Additional sampling levels are restricted to Val")
    levels = paired.VAL_CURVE if curve else LEVELS
    return tuple((generate_cgan._alpha_name(alpha), alpha) for alpha in levels)


def locations(split, smoke=False, *, variant=DEFAULT, curve=False):
    labels_for(variant)
    if split not in PINS_COUNTS or ((smoke or curve) and split != "val"):
        raise ValueError("Expected val or test, with smoke and curves restricted to val")
    suffix = "_val" if split == "val" else ""
    name = f"cgan_{variant}_" + ("curve" if curve else "paired") + suffix
    if smoke:
        return Path("outputs/smoke") / name, Path("outputs/reports/validation") / (name + "_smoke")
    return Path("outputs/anonymized_" + name), Path("outputs/reports/validation") / name


def prior_validation_runs(split, variant):
    """Reuse all earlier Val predictions while keeping the Test comparison fixed."""
    if split != "val":
        return {}
    index = paired.EXPRESSION_VARIANTS.index(variant)
    return {
        labels_for(v)[-1]: locations("val", variant=v)[1]
        for v in paired.EXPRESSION_VARIANTS[:index]
    }


def verified_archive(path, expected):
    if paired.sha256(path) != expected:
        raise ValueError(f"Changed prediction archive at {path}")
    with np.load(path) as f:
        return dict(f)


def joint_config(split, images, reports, label, variant=DEFAULT, *, curve=False):
    config = load_runtime_config(TEMPLATE[split], "joint_eval")
    if config["data"]["split"] != split or tuple(config["anonymized"]["runs"]) != RUNS:
        raise ValueError("Unexpected joint template")
    if label not in labels_for(variant):
        raise ValueError("Checkpoint label does not belong to this comparison")
    config["experiment"] = f"cGAN-{variant.replace('_', '-')}-{split}-{label}"
    config["anonymized"]["root"] = str(images / label)
    config["anonymized"]["runs"] = [name for name, _ in level_names(split, curve)]
    config["output"] = {
        key: str(reports / "joint" / f"{label}.{extension}")
        for key, extension in (("report", "json"), ("table", "csv"), ("plot", "png"))
    }
    return config


def verify_evaluators(split):
    models = load_runtime_config(TEMPLATE[split], "joint_eval")["models"]
    weights = {k: paired.sha256(Path(v["checkpoint"])) for k, v in models.items()}
    if weights != FROZEN:
        raise ValueError("Frozen scratch evaluator checkpoint changed")
    return weights


def joint(split, images, reports, variant, *, curve=False):
    verify_evaluators(split)
    for label in labels_for(variant):
        config = joint_config(split, images, reports, label, variant, curve=curve)
        predictions = reports / "joint" / f"{label}.npz"
        if predictions.exists():
            raise FileExistsError(predictions)
        path = save_config(reports / "joint", label, config, "joint_eval")
        result = eval_joint.evaluate(argparse.Namespace(
            config=path, project_root=None, limit=None, device="cuda",
            predictions=str(predictions),
        ))
        print("JOINT_OK", split, label, result["samples"], flush=True)


def quality_config(split, images, reports, variant=DEFAULT, *, curve=False):
    cfg = load_runtime_config("configs/eval/quality_cgan_val.yaml", "quality_eval")
    cfg["experiment"] = f"cGAN-{variant.replace('_', '-')}-quality-{split}"
    cfg["data"]["split"] = split
    cfg["data"]["reference_cache"] = str(reports / "quality/reference")
    cfg["detection"]["cache_root"] = str(reports / "quality/detections")
    cfg["runs"] = [
        dict(name=f"{label}_{run}", method="cgan", strength=level, root=str(images / label / run))
        for label in labels_for(variant) for run, level in level_names(split, curve)
    ]
    cfg["output"] = {
        "report": str(reports / "quality/results.json"),
        "table": str(reports / "quality/results.csv"),
    }
    return cfg


def quality(split, images, reports, variant, *, curve=False):
    config = quality_config(split, images, reports, variant, curve=curve)
    path = save_config(reports / "quality", "protocol", config, "quality_eval")
    args = argparse.Namespace(config=path, project_root=None, device="cuda")
    result = eval_quality.evaluate(args)
    if result["split"] != split or (
        result["samples"], result["missing_geometry"]
    ) != PINS_COUNTS[split]:
        raise ValueError("Invalid quality subset")
    if len(result["runs"]) != len(config["runs"]) or any(
        not math.isfinite(item["clean_fid"]) or not 0 < item["face_detection_rate"] <= 1
        for item in result["runs"]
    ):
        raise ValueError("Invalid quality evaluation")


def latency_config(reports, label, variant=DEFAULT):
    config = load_runtime_config("configs/eval/latency.yaml", "latency_benchmark")
    source = paired.CONFIGS[label.removesuffix("_best")]
    model = load_runtime_config(source, "cgan")
    config["experiment"] = f"cGAN-{variant.replace('_', '-')}-latency-val-{label}"
    config["data"]["split"] = "val"
    config["cgan"] = {
        "config": source,
        "checkpoint": str(Path(model["output"]["checkpoint_dir"]) / "best.pt"),
        "calibration_path": model["aux_identity"]["calibration_path"],
        "alpha": 1.0,
        "device": "cuda",
    }
    config["output"] = {
        "report": str(reports / "latency" / f"{label}.json"),
        "table": str(reports / "latency" / f"{label}.csv"),
    }
    return config


def latency(reports, variant=DEFAULT):
    for label in labels_for(variant):
        config = latency_config(reports, label, variant)
        path = save_config(reports / "latency", label, config, "latency_benchmark")
        args = argparse.Namespace(config=path, project_root=None, cgan_only=True)
        result = benchmark_anonymizers.benchmark(args)
        if [(r["method"], r["batch_size"]) for r in result["rows"]] != [
            ("cgan", size) for size in config["benchmark"]["batch_sizes"]
        ]:
            raise ValueError("Unexpected latency scope")
        print("LATENCY_OK", label, result["rows"], flush=True)


def compare_means(before, after, labels):
    left = np.asarray(before, dtype=np.float64)
    right = np.asarray(after, dtype=np.float64)
    if left.ndim != 1 or left.shape != right.shape or left.shape != labels.shape or not len(left):
        raise ValueError("Paired scalar shapes differ")
    diff = right - left
    if not np.isfinite(diff).all():
        raise ValueError("Non-finite paired metric")
    return dict(baseline=float(left.mean()), candidate=float(right.mean()),
                delta=float(diff.mean()), ci95=cluster_interval(diff, labels))


def compare_expressions(original, before, after, labels):
    if original.shape != (len(labels), 7):
        raise ValueError("Expected one seven-class prediction per identity label")
    predictions = original.argmax(1)
    left, right = (p.argmax(1) == predictions for p in (before, after))
    agreement = compare_means(left, right, labels)
    mask = predictions != CLASSES.index("neutral")
    non_neutral = None
    if mask.any():
        non_neutral = compare_means(left[mask], right[mask], labels[mask])
        non_neutral.update(samples=int(mask.sum()), identities=len(np.unique(labels[mask])))
    _, group = np.unique(labels, return_inverse=True)
    n = int(group.max()) + 1
    draws = np.random.default_rng(42).integers(n, size=(5000, n))
    weights = np.zeros((len(draws), n))
    np.add.at(weights, (np.arange(len(draws))[:, None], draws), 1)
    scores = [expression_consistency(original, x)["macro_ecr"] for x in (before, after)]
    macro = [macro_draws(original, x, group, weights) for x in (before, after)]
    return {
        "ecr": agreement,
        "non_neutral_ecr": non_neutral,
        "macro_ecr": dict(baseline=scores[0], candidate=scores[1], delta=scores[1] - scores[0],
                          **interval(macro[1] - macro[0])),
    }


def audit_pairing(split, images, reports, variant=DEFAULT, *, curve=False):
    """Tie every generated image and proxy to the same historical paths and checkpoints."""
    pairing = read(reports / "proxy_pairing.json")
    meta = read(reports / "pins_au_comparison.json")
    historical = read(HISTORY[split] / "pins_au_comparison.json")
    if (
        meta["split"] != split or historical.get("split", "test") != split
        or meta["teacher"] != historical["teacher"] or meta["au_order"] != historical["au_order"]
        or meta["samples"] != historical["samples"] or meta["samples"] != PINS_COUNTS[split][0]
    ):
        raise ValueError("AU teacher, order or sample split differs")
    if not (historical["proxy_pairing_sha256"] == meta["proxy_pairing_sha256"]
            == paired.sha256(reports / "proxy_pairing.json")):
        raise ValueError("Historical proxy assignment or order changed")
    for folder, record in ((reports, meta), (HISTORY[split], historical)):
        if paired.sha256(folder / "paired_predictions.npz") != record["arrays_sha256"]:
            raise ValueError("AU prediction archive changed")
    with np.load(reports / "paired_predictions.npz") as f, np.load(
        HISTORY[split] / "paired_predictions.npz"
    ) as old:
        for key in ("paths", "proxy_indices", "source_embeddings", "proxy_embeddings", "target_au"):
            np.testing.assert_array_equal(f[key], old[key])
        for label in ("v6_best", "v8_best") if split == "test" else ("v6_best",):
            for run in RUNS:
                key = f"{label}_{run}_prediction"
                np.testing.assert_array_equal(f[key], old[key])
        arrays = dict(f)
    records = load_runtime_config(TEMPLATE[split], "joint_eval")["data"]
    selected, skipped = eval_joint._eligible_records(
        Path(records["manifest"]), Path(records["geometry_root"]), split, "skip", None
    )
    paths = [r.path for r in selected]
    if (len(paths), skipped) != PINS_COUNTS[split]:
        raise ValueError("Unexpected Pins sample counts")
    if paths != [item["input"] for item in pairing["items"]] or len(set(paths)) != len(paths):
        raise ValueError("Sample order or membership differs from the split")
    np.testing.assert_array_equal(arrays["paths"], paths)
    assignments = [item["proxy_index"] for item in pairing["items"]]
    np.testing.assert_array_equal(arrays["proxy_indices"], assignments)
    training = read(reports / "training_completion.json")["versions"]
    old_training = read(HISTORY[split] / "training_completion.json")["versions"]
    for label in labels_for(variant):
        version = label.removesuffix("_best")
        checkpoint = training[version]["checkpoints"]["best"]
        if version in old_training and (
            checkpoint["sha256"] != old_training[version]["checkpoints"]["best"]["sha256"]
        ):
            raise ValueError(f"Baseline checkpoint has changed for {label}")
        for run, level in level_names(split, curve):
            folder = images / label / run
            m = eval_joint._validate_run(
                folder, selected, require_exact_subset=True, canvas_size=(256, 256)
            )
            if (
                m["split"] != split or m["method"] != "cgan" or m["alpha"] != level
                or m["strength"] != level or m["skipped_missing_geometry"] != skipped
                or m["proxy_pairing_sha256"] != meta["proxy_pairing_sha256"]
                or m["checkpoint_sha256"] != checkpoint["sha256"]
                or m["checkpoint_epoch"] != checkpoint["epoch"]
                or m["conditioning_contract"] != checkpoint["conditioning_contract"]
                or [i["input"] for i in m["items"]] != paths
                or [i["proxy_index"] for i in m["items"]] != assignments
                or any(i["mask_source"] != "cached_inner_face_mask" for i in m["items"])
                or sum(1 for _ in folder.rglob("*.png")) != len(selected)
            ):
                raise ValueError(f"Unpaired manifest in {folder}")
            key = f"{label}_{run}"
            errors = np.abs(arrays[key + "_prediction"] - arrays["target_au"])
            np.testing.assert_array_equal(errors, arrays[key + "_error"])
            np.testing.assert_allclose(float(errors.mean()), meta["runs"][key]["raw_au_mae"])
    return arrays, np.array([r.label for r in selected])


def verify_pngs(reference, current, paths):
    """Accept differences in PNG compression only when all decoded pixels agree."""
    for name in paths:
        relative = Path(name).with_suffix(".png")
        old, new = reference / relative, current / relative
        if old.read_bytes() == new.read_bytes():
            continue
        with Image.open(old) as a, Image.open(new) as b:
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b), err_msg=str(relative))
    return len(paths)


def privacy_budget_points(reference, candidate):
    """First sampled positive alpha meeting both v6 limits, without consulting FER."""
    points = {}
    for baseline in reference:
        if baseline["strength"] not in (0.5, 1.0):
            continue
        limit = baseline["privacy"]
        eligible = [
            row["strength"] for row in candidate if row["strength"] > 0
            and row["privacy"]["closed_set"]["top1"] <= limit["closed_set"]["top1"]
            and row["privacy"]["paired_tar_at_val_far"] <= limit["paired_tar_at_val_far"]
        ]
        points[baseline["run"]] = min(eligible, default=None)
    return points


def summary(split, images, reports, variant, *, curve=False):
    labels = labels_for(variant)
    samples = level_names(split, curve)
    runs = [run for run, _ in samples]
    if curve:
        anchors, origin = locations(split, variant=variant)
        anchor_report = read(origin / "comparison.json")
        if (
            anchor_report["candidate"] != labels[-1] or anchor_report["split"] != split
            or anchor_report["evaluator_sha256"] != FROZEN
            or not anchor_report["reference_replayed"]
        ):
            raise ValueError("Val anchor comparison changed")
    destination = reports / "comparison.json"
    if destination.exists():
        raise FileExistsError(destination)
    au, ids = audit_pairing(split, images, reports, variant, curve=curve)
    metrics, arrays, replayed = {}, {}, {}
    for label in labels:
        folder = reports / "joint"
        if load_runtime_config(folder / f"{label}.yaml", "joint_eval") != joint_config(
            split, images, reports, label, variant, curve=curve
        ):
            raise ValueError(f"Joint configuration changed for {label}")
        report = read(folder / f"{label}.json")
        if (
            report["split"] != split or report["samples"] != len(ids)
            or report["identity_checkpoint_epoch"] != 69
            or report["expression_checkpoint_epoch"] != 49
            or report["far_calibration"]["split"] != "val"
            or report["far_calibration"]["target"] != 0.01
            or report["missing_geometry"] != PINS_COUNTS[split][1]
            or report["far_calibration"]["evaluated_on_calibration_set"] != (split == "val")
            or [r["run"] for r in report["runs"]] != ["original", *runs]
            or [r["strength"] for r in report["runs"][1:]] != [x for _, x in samples]
        ):
            raise ValueError(f"Invalid split or evaluator at {label}")
        if metrics and report["far_calibration"] != metrics[labels[0]]["far_calibration"]:
            raise ValueError("M1 calibration mismatch")
        metrics[label] = report
        with np.load(folder / f"{label}.npz") as f:
            arrays[label] = dict(f)
        a = arrays[label]
        np.testing.assert_array_equal(a["paths"], au["paths"])
        np.testing.assert_array_equal(a["labels"], ids)
        for key in ("original_features", "original_probabilities",
                    "original_top1_hits", "original_top5_hits"):
            np.testing.assert_array_equal(a[key], arrays[labels[0]][key])
        threshold = report["far_calibration"]["threshold"]
        for row in report["runs"][1:]:
            key = row["run"]
            privacy = row["privacy"]
            consistency = expression_consistency(
                a["original_probabilities"], a[key + "_probabilities"]
            )
            np.testing.assert_allclose(
                [privacy["closed_set"]["top1"], privacy["closed_set"]["top5"],
                 privacy["paired_tar_at_val_far"],
                 row["utility"]["ecr"], row["utility"]["macro_ecr"]],
                [a[key + "_top1_hits"].mean(), a[key + "_top5_hits"].mean(),
                 (a[key + "_cosine"] >= threshold).mean(),
                 consistency["ecr"], consistency["macro_ecr"]], rtol=0, atol=1e-12,
            )
        if curve:
            replayed[label] = sum(
                verify_pngs(anchors / label / key, images / label / key, au["paths"])
                for key in RUNS
            )
            archived = verified_archive(
                origin / "joint" / f"{label}.npz", anchor_report["arrays_sha256"][label]
            )
            for key, values in archived.items():
                np.testing.assert_array_equal(a[key], values, err_msg=f"{label}/{key}")
            if threshold != anchor_report["threshold"]:
                raise ValueError("Val curve calibration changed")
        elif label == "v6_best" or (split == "test" and label == "v8_best"):
            template = (TEMPLATE[split] if label == "v6_best" else
                        Path("configs/eval/joint_cgan_v8_best_paired_v6_v8.yaml"))
            old_config = load_runtime_config(template, "joint_eval")
            old_root = Path(old_config["anonymized"]["root"])
            replayed[label] = sum(
                verify_pngs(old_root / key, images / label / key, au["paths"]) for key in RUNS
            )
            previous = read(Path(old_config["output"]["report"]))
            for old, new in zip(previous["runs"], report["runs"], strict=True):
                if old["privacy"] != new["privacy"] or old["utility"] != new["utility"]:
                    raise ValueError(f"Historical score replay failed for {label} {new['run']}")
            if previous["alpha_monotonicity"] != report["alpha_monotonicity"]:
                raise ValueError(f"Historical monotonicity replay failed for {label}")
    candidate = labels[-1]
    after = arrays[candidate]
    prior = {} if curve else prior_validation_runs(split, variant)
    for label, folder in prior.items():
        previous = read(folder / "comparison.json")
        if (
            previous["candidate"] != label or previous["split"] != split
            or previous["evaluator_sha256"] != FROZEN or not previous["reference_replayed"]
            or previous["threshold"] != threshold
        ):
            raise ValueError("Prior validation protocol changed")
        metrics[label] = read(folder / "joint" / f"{label}.json")
        arrays[label] = verified_archive(
            folder / "joint" / f"{label}.npz", previous["arrays_sha256"][label]
        )
        for field in ("paths", "labels", "original_features", "original_probabilities"):
            np.testing.assert_array_equal(arrays[label][field], after[field])
        meta = read(folder / "pins_au_comparison.json")
        if paired.sha256(reports / "proxy_pairing.json") != meta["proxy_pairing_sha256"]:
            raise ValueError("Prior validation proxy assignment changed")
        baseline = verified_archive(folder / "paired_predictions.npz", meta["arrays_sha256"])
        for field in (
            "paths", "proxy_indices", "source_embeddings", "proxy_embeddings", "target_au",
        ):
            np.testing.assert_array_equal(baseline[field], au[field])
        for level in RUNS:
            key = f"{label}_{level}_error"
            au[key] = baseline[key]
    comparisons = {}
    for label in (*labels[:-1], *prior):
        before = arrays[label]
        rows = {}
        for key in runs:
            rows[key] = {
                **compare_expressions(
                    before["original_probabilities"], before[key + "_probabilities"],
                    after[key + "_probabilities"], ids,
                ),
                "tar": compare_means(before[key + "_cosine"] >= threshold,
                                     after[key + "_cosine"] >= threshold, ids),
                "top1": compare_means(before[key + "_top1_hits"], after[key + "_top1_hits"], ids),
                "cosine": compare_means(before[key + "_cosine"], after[key + "_cosine"], ids),
                "au_mae": compare_means(au[f"{label}_{key}_error"].mean(1),
                                        au[f"{candidate}_{key}_error"].mean(1), ids),
            }
        monotonic = []
        for name, group in ((label, before), (candidate, after)):
            cosine = np.stack([group[key + "_cosine"] for key in runs]).astype(np.float64)
            monotonic.append(np.all(np.diff(cosine, axis=0) <= 1e-6, axis=0))
            assert_rate = metrics[name]["alpha_monotonicity"]["sample_monotonic_rate"]
            np.testing.assert_equal(monotonic[-1].mean(), assert_rate)
        metric = "eleven_point_monotonic" if curve else "three_point_monotonic"
        rows[metric] = compare_means(*monotonic, ids)
        comparisons[label] = rows
    result = dict(
        split=split, samples=len(ids), identities=len(np.unique(ids)), threshold=threshold,
        commit=paired.git_commit(Path.cwd()), reference_replayed=True,
        historical_pixel_parity=replayed,
        prior_reports={k: str(v) for k, v in prior.items()},
        evaluator_sha256=verify_evaluators(split),
        arrays_sha256={k: paired.sha256(reports / "joint" / f"{k}.npz") for k in labels},
        candidate=candidate, comparisons=comparisons, draws=5000, seed=42,
        unit="image-weighted means, identities resampled jointly",
    )
    if curve:
        result["val_alphas"] = [alpha for _, alpha in samples]
        result["v6_privacy_budget_alphas"] = privacy_budget_points(
            metrics["v6_best"]["runs"][1:], metrics[candidate]["runs"][1:]
        )
    write_json(destination, result)
    print("PAIRED_CHECKS_OK", split, len(ids), comparisons["v6_best"]["cgan_alpha1"], flush=True)


def smoke(images, reports, variant, *, curve=False):
    """Check the native generation route against shared-tensor scoring on Pins Val only."""
    labels = labels_for(variant)
    count = 256
    runs, levels = zip(*level_names("val", curve), strict=True)
    native = reports / "native"
    torch.cuda.reset_peak_memory_stats()
    paired.main([
        "--comparison", variant.replace("_", "-"), "--split", "val", "--limit", str(count),
        "--output-root", str(images), "--report-root", str(reports),
        *(["--val-curve"] if curve else []),
    ])
    for label in labels:
        manifests = generate_cgan.generate(argparse.Namespace(
            project_root=None, config=paired.CONFIGS[label.removesuffix("_best")], device="cuda",
            input=None, manifest=None, geometry_root="data/processed/pins/geometry", split="val",
            missing_geometry="skip", limit=count, batch_size=96, workers=8, checkpoint=None,
            calibration_path=None, alphas=levels if curve else None,
            output=str(native / label), overwrite=False,
        ))
        for m, run in zip(manifests, runs, strict=True):
            if m["count"] != count:
                raise ValueError("Unexpected smoke count")
            verify_pngs(
                native / label / run, images / label / run, [i["input"] for i in m["items"]]
            )
    verify_evaluators("val")
    config = joint_config("val", images, reports, labels[-1], variant, curve=curve)
    path = save_config(reports, "joint_smoke", config, "joint_eval")
    joint_report = eval_joint.evaluate(argparse.Namespace(
        config=path, device="cuda", project_root=None, limit=count,
        predictions=str(reports / "joint_smoke.npz"),
    ))
    data = config["data"]
    rows, _ = eval_joint._eligible_records(
        Path(data["manifest"]), Path(data["geometry_root"]), "val", "skip", count
    )
    subset = reports / "smoke_val.csv"
    write_manifest(subset, rows)
    config = quality_config("val", images, reports, variant, curve=curve)
    config["data"]["manifest"] = str(subset)
    config["runs"] = [config["runs"][-1]]
    path = save_config(reports, "quality_smoke", config, "quality_eval")
    quality_report = eval_quality.evaluate(argparse.Namespace(
        config=path, device="cuda", project_root=None,
    ))
    if joint_report["samples"] != count or quality_report["samples"] != count:
        raise ValueError("Reduced evaluation set changed")
    result = dict(native_parity_images=count * len(labels) * len(runs),
                  joint_samples=count, quality_samples=count,
                  allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                  reserved_gib=torch.cuda.max_memory_reserved() / 2**30)
    write_json(reports / "parity.json", result)
    print("SMOKE_OK", result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "joint", "quality", "summary", "latency"))
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--val-curve", action="store_true", help="Separate eleven-level Val run")
    parser.add_argument("--variant", choices=paired.EXPRESSION_VARIANTS, default=DEFAULT)
    args = parser.parse_args()
    variant = args.variant
    if args.phase in {"smoke", "latency"} and args.split != "val":
        parser.error("Smoke and latency checks are restricted to Val")
    if args.val_curve and (args.split != "val" or args.phase == "latency"):
        parser.error("--val-curve is only for Val generation and scoring")
    if args.phase == "smoke":
        images, reports = locations("val", smoke=True, variant=variant, curve=args.val_curve)
        smoke(images, reports, variant, curve=args.val_curve)
    elif args.phase == "latency":
        latency(locations("val", variant=variant)[1], variant)
    else:
        action = {"joint": joint, "quality": quality, "summary": summary}[args.phase]
        images, reports = locations(args.split, variant=variant, curve=args.val_curve)
        action(args.split, images, reports, variant, curve=args.val_curve)


if __name__ == "__main__":
    main()
