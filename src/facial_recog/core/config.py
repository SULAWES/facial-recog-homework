from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Literal

import yaml

RuntimeConfigKind = Literal[
    "data",
    "face_id",
    "fer",
    "ferplus",
    "baseline",
    "face_geometry",
    "joint_eval",
    "quality_eval",
    "external_eval",
    "latency_benchmark",
    "cgan",
    "controlnet",
    "geoanon",
]


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping and fail early on malformed top-level content."""
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping in {config_path}")
    return value


def _mapping(value: object, context: str) -> dict[str, Any]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{context} must be a string-keyed mapping")
    return value


def _exact_keys(value: object, required: set[str], context: str) -> dict[str, Any]:
    mapping = _mapping(value, context)
    missing = required - mapping.keys()
    unknown = mapping.keys() - required
    if missing or unknown:
        details = []
        if missing:
            details.append(f"missing={sorted(missing)}")
        if unknown:
            details.append(f"unknown={sorted(unknown)}")
        raise ValueError(f"Invalid keys in {context}: {', '.join(details)}")
    return mapping


def _choice(value: object, choices: set[object], context: str) -> None:
    if value not in choices:
        raise ValueError(f"{context} must be one of {sorted(choices, key=str)}; got {value!r}")


def _positive(value: object, context: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{context} must be numeric")
    number = float(value)
    if number < 0 if allow_zero else number <= 0:
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{context} must be {qualifier}; got {number}")
    return number


def _size_pair(value: object, context: str) -> tuple[int, int]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{context} must be a two-element list")
    width, height = value
    if isinstance(width, bool) or isinstance(height, bool):
        raise ValueError(f"{context} dimensions must be integers")
    if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
        raise ValueError(f"{context} dimensions must be positive integers")
    return width, height


def _validate_data(config: dict[str, Any]) -> None:
    _exact_keys(config, {"seed", "pins", "celebahq", "fer2013"}, "data config")
    pins = _exact_keys(
        config["pins"],
        {"root", "manifest", "split_ratio", "phash_hamming_threshold"},
        "data.pins",
    )
    ratios = pins["split_ratio"]
    if not isinstance(ratios, list) or len(ratios) != 3:
        raise ValueError("data.pins.split_ratio must contain train/val/test ratios")
    numeric_ratios = [_positive(value, "data.pins.split_ratio") for value in ratios]
    if abs(sum(numeric_ratios) - 1.0) > 1e-6:
        raise ValueError("data.pins.split_ratio must sum to one")
    _positive(pins["phash_hamming_threshold"], "data.pins.phash_hamming_threshold", allow_zero=True)
    celebahq = _exact_keys(
        config["celebahq"], {"root", "manifest", "train_size"}, "data.celebahq"
    )
    _positive(celebahq["train_size"], "data.celebahq.train_size")
    fer = _exact_keys(
        config["fer2013"], {"root", "manifest", "train_ratio", "classes"}, "data.fer2013"
    )
    ratio = _positive(fer["train_ratio"], "data.fer2013.train_ratio")
    if ratio >= 1:
        raise ValueError("data.fer2013.train_ratio must be below one")
    if not isinstance(fer["classes"], list) or not fer["classes"]:
        raise ValueError("data.fer2013.classes must be a non-empty list")


def _validate_face_id(config: dict[str, Any]) -> None:
    _exact_keys(
        config,
        {
            "experiment",
            "seed",
            "precision",
            "model",
            "loss",
            "optimizer",
            "scheduler",
            "epochs",
            "batch_size",
            "fine_tuning",
        },
        "face_id config",
    )
    _choice(config["precision"], {"fp16", "bf16"}, "face_id.precision")
    model = _exact_keys(
        config["model"],
        {
            "backbone",
            "embedding_dim",
            "num_classes",
            "input_size",
            "weights",
            "normalization",
        },
        "face_id.model",
    )
    _choice(model["backbone"], {"resnet50"}, "face_id.model.backbone")
    _choice(model["weights"], {"none", "imagenet1k_v2"}, "face_id.model.weights")
    _choice(model["normalization"], {"arcface", "imagenet"}, "face_id.model.normalization")
    if model["weights"] != "none" and model["normalization"] != "imagenet":
        raise ValueError("pretrained face_id models require ImageNet normalization")
    input_width, input_height = _size_pair(model["input_size"], "face_id.model.input_size")
    if input_width != input_height:
        raise ValueError("face_id.model.input_size must be square")
    _positive(model["embedding_dim"], "face_id.model.embedding_dim")
    _positive(model["num_classes"], "face_id.model.num_classes")
    loss = _exact_keys(
        config["loss"],
        {"name", "scale", "margin", "margin_warmup_epochs"},
        "face_id.loss",
    )
    _choice(loss["name"], {"arcface"}, "face_id.loss.name")
    _positive(loss["scale"], "face_id.loss.scale")
    _positive(loss["margin"], "face_id.loss.margin", allow_zero=True)
    _positive(loss["margin_warmup_epochs"], "face_id.loss.margin_warmup_epochs", allow_zero=True)
    optimizer = _mapping(config["optimizer"], "face_id.optimizer")
    _choice(optimizer.get("name"), {"sgd", "adamw"}, "face_id.optimizer.name")
    if optimizer["name"] == "sgd":
        optimizer = _exact_keys(
            optimizer, {"name", "lr", "momentum", "weight_decay"}, "face_id.optimizer"
        )
        _positive(optimizer["lr"], "face_id.optimizer.lr")
        _positive(optimizer["momentum"], "face_id.optimizer.momentum", allow_zero=True)
    else:
        optimizer = _exact_keys(
            optimizer,
            {"name", "backbone_lr", "head_lr", "weight_decay"},
            "face_id.optimizer",
        )
        _positive(optimizer["backbone_lr"], "face_id.optimizer.backbone_lr")
        _positive(optimizer["head_lr"], "face_id.optimizer.head_lr")
    _positive(optimizer["weight_decay"], "face_id.optimizer.weight_decay", allow_zero=True)
    scheduler = _exact_keys(config["scheduler"], {"name"}, "face_id.scheduler")
    _choice(scheduler["name"], {"cosine"}, "face_id.scheduler.name")
    fine_tuning = _exact_keys(
        config["fine_tuning"], {"freeze_backbone_epochs"}, "face_id.fine_tuning"
    )
    freeze_epochs = _positive(
        fine_tuning["freeze_backbone_epochs"],
        "face_id.fine_tuning.freeze_backbone_epochs",
        allow_zero=True,
    )
    if freeze_epochs > int(config["epochs"]):
        raise ValueError("face_id.fine_tuning.freeze_backbone_epochs exceeds epochs")


def _validate_ferplus(config: dict[str, Any]) -> None:
    """M3+ v1 has one fixed architecture, objective and training schedule."""
    _exact_keys(
        config,
        {
            "experiment", "seed", "precision", "model", "loss", "optimizer", "scheduler",
            "epochs", "batch_size", "augmentation", "preprocessing",
        },
        "ferplus config",
    )
    if config["experiment"] != "M3+ v1" or config["precision"] != "fp16":
        raise ValueError("ferplus requires M3+ v1 with fp16 precision")
    if type(config["epochs"]) is not int or config["epochs"] != 40:
        raise ValueError("ferplus.epochs must be 40")
    if type(config["seed"]) is not int or not 0 <= config["seed"] < 2**32:
        raise ValueError("Invalid ferplus.seed")
    if type(config["batch_size"]) is not int or config["batch_size"] <= 0:
        raise ValueError("Invalid ferplus.batch_size")
    model = _exact_keys(
        config["model"],
        {"architecture", "depth", "in_channels", "num_classes", "input_size", "weights", "dropout"},
        "ferplus.model",
    )
    if (
        model["architecture"] != "torchvision_resnet34"
        or model["weights"] != "imagenet1k_v1"
        or _size_pair(model["input_size"], "ferplus.model.input_size") != (112, 112)
        or any(
            type(model[key]) is not int or model[key] != value
            for key, value in (("depth", 34), ("in_channels", 1), ("num_classes", 9))
        )
    ):
        raise ValueError("ferplus.model requires ImageNet R34, 1x112x112 input and 9 outputs")
    if config["loss"] != {"name": "soft_target_cross_entropy"}:
        raise ValueError("ferplus.loss requires unweighted, unsmoothed soft-target CE")
    if config["scheduler"] != {"name": "cosine"}:
        raise ValueError("ferplus.scheduler must be cosine")
    opt = _exact_keys(
        config["optimizer"], {"name", "backbone_lr", "head_lr", "weight_decay"},
        "ferplus.optimizer",
    )
    if opt["name"] != "adamw":
        raise ValueError("ferplus.optimizer must be adamw")
    aug = _exact_keys(
        config["augmentation"],
        {"horizontal_flip_probability", "random_erasing_probability", "translation_ratio"},
        "ferplus.augmentation",
    )
    pre = _exact_keys(
        config["preprocessing"], {"clahe_clip_limit", "clahe_tile_grid_size"},
        "ferplus.preprocessing",
    )
    _size_pair(pre["clahe_tile_grid_size"], "ferplus.preprocessing.clahe_tile_grid_size")
    for key, value in {
        "dropout": model["dropout"], **aug, "backbone_lr": opt["backbone_lr"],
        "head_lr": opt["head_lr"], "weight_decay": opt["weight_decay"],
        "clahe_clip_limit": pre["clahe_clip_limit"],
    }.items():
        allow_zero = key in aug or key in ("weight_decay", "dropout")
        number = _positive(value, f"ferplus.{key}", allow_zero=allow_zero)
        if (
            not math.isfinite(number)
            or (key == "dropout" and number >= 1)
            or (key == "translation_ratio" and number >= 0.5)
            or (key in aug and number > 1)
        ):
            raise ValueError(f"Invalid ferplus.{key}")


def _validate_fer(config: dict[str, Any]) -> None:
    _exact_keys(
        config,
        {
            "experiment",
            "seed",
            "precision",
            "model",
            "loss",
            "optimizer",
            "scheduler",
            "epochs",
            "batch_size",
            "fine_tuning",
            "augmentation",
            "early_stopping",
            "preprocessing",
        },
        "fer config",
    )
    _choice(config["precision"], {"fp16", "bf16"}, "fer.precision")
    model = _exact_keys(
        config["model"],
        {
            "architecture",
            "depth",
            "in_channels",
            "num_classes",
            "input_size",
            "weights",
            "dropout",
        },
        "fer.model",
    )
    _choice(
        model["architecture"],
        {"resnet_cbam", "torchvision_resnet34"},
        "fer.model.architecture",
    )
    _choice(model["depth"], {18, 34}, "fer.model.depth")
    _choice(model["weights"], {"none", "imagenet1k_v1"}, "fer.model.weights")
    if model["architecture"] == "resnet_cbam" and model["weights"] != "none":
        raise ValueError("fer.model.weights are unsupported for resnet_cbam")
    if model["architecture"] == "torchvision_resnet34" and model["weights"] == "none":
        raise ValueError("torchvision_resnet34 requires ImageNet weights")
    if model["architecture"] == "torchvision_resnet34" and model["depth"] != 34:
        raise ValueError("torchvision_resnet34 requires fer.model.depth=34")
    input_width, input_height = _size_pair(model["input_size"], "fer.model.input_size")
    if input_width != input_height:
        raise ValueError("fer.model.input_size must be square")
    loss = _exact_keys(
        config["loss"], {"name", "beta", "label_smoothing"}, "fer.loss"
    )
    _choice(
        loss["name"],
        {"effective_number_label_smoothing_ce"},
        "fer.loss.name",
    )
    optimizer = _mapping(config["optimizer"], "fer.optimizer")
    _choice(optimizer.get("name"), {"sgd", "adamw"}, "fer.optimizer.name")
    if optimizer["name"] == "sgd":
        optimizer = _exact_keys(
            optimizer, {"name", "lr", "momentum", "weight_decay"}, "fer.optimizer"
        )
        _positive(optimizer["lr"], "fer.optimizer.lr")
        _positive(optimizer["momentum"], "fer.optimizer.momentum", allow_zero=True)
    else:
        optimizer = _exact_keys(
            optimizer,
            {"name", "backbone_lr", "head_lr", "weight_decay"},
            "fer.optimizer",
        )
        _positive(optimizer["backbone_lr"], "fer.optimizer.backbone_lr")
        _positive(optimizer["head_lr"], "fer.optimizer.head_lr")
    _positive(optimizer["weight_decay"], "fer.optimizer.weight_decay", allow_zero=True)
    scheduler = _exact_keys(config["scheduler"], {"name"}, "fer.scheduler")
    _choice(scheduler["name"], {"cosine"}, "fer.scheduler.name")
    augmentation = _exact_keys(
        config["augmentation"],
        {"horizontal_flip_probability", "random_erasing_probability", "translation_ratio"},
        "fer.augmentation",
    )
    for key, value in augmentation.items():
        number = _positive(value, f"fer.augmentation.{key}", allow_zero=True)
        if number > 1:
            raise ValueError(f"fer.augmentation.{key} must not exceed one")
    early_stopping = _exact_keys(
        config["early_stopping"], {"patience", "min_delta", "min_epochs"}, "fer.early_stopping"
    )
    _positive(early_stopping["patience"], "fer.early_stopping.patience")
    _positive(early_stopping["min_delta"], "fer.early_stopping.min_delta", allow_zero=True)
    _positive(early_stopping["min_epochs"], "fer.early_stopping.min_epochs")
    preprocessing = _exact_keys(
        config["preprocessing"],
        {"clahe_clip_limit", "clahe_tile_grid_size"},
        "fer.preprocessing",
    )
    _positive(preprocessing["clahe_clip_limit"], "fer.preprocessing.clahe_clip_limit")
    _size_pair(preprocessing["clahe_tile_grid_size"], "fer.preprocessing.clahe_tile_grid_size")
    fine_tuning = _exact_keys(
        config["fine_tuning"], {"freeze_backbone_epochs"}, "fer.fine_tuning"
    )
    freeze_epochs = _positive(
        fine_tuning["freeze_backbone_epochs"],
        "fer.fine_tuning.freeze_backbone_epochs",
        allow_zero=True,
    )
    if freeze_epochs > int(config["epochs"]):
        raise ValueError("fer.fine_tuning.freeze_backbone_epochs exceeds epochs")


def _validate_baseline(config: dict[str, Any]) -> None:
    _exact_keys(
        config,
        {
            "input_root",
            "output_root",
            "manifest",
            "geometry_root",
            "split",
            "missing_geometry",
            "coordinate_space",
            "canvas_size",
            "png_compress_level",
            "methods",
            "mask",
        },
        "baseline config",
    )
    _choice(config["missing_geometry"], {"error", "skip", "fallback"}, "baseline.missing_geometry")
    _choice(config["coordinate_space"], {"geometry_canvas"}, "baseline.coordinate_space")
    _size_pair(config["canvas_size"], "baseline.canvas_size")
    compress_level = _positive(
        config["png_compress_level"], "baseline.png_compress_level", allow_zero=True
    )
    if compress_level > 9:
        raise ValueError("baseline.png_compress_level must be within [0, 9]")
    methods = _exact_keys(config["methods"], {"gaussian", "mosaic"}, "baseline.methods")
    for name, method in methods.items():
        values = _exact_keys(method, {"strengths"}, f"baseline.methods.{name}")["strengths"]
        if not isinstance(values, list) or not values:
            raise ValueError(f"baseline.methods.{name}.strengths must be a non-empty list")
        for value in values:
            _positive(value, f"baseline.methods.{name}.strengths")
    mask = _exact_keys(config["mask"], {"kind", "feather_radius"}, "baseline.mask")
    _choice(mask["kind"], {"inner_face_mask"}, "baseline.mask.kind")
    _positive(mask["feather_radius"], "baseline.mask.feather_radius", allow_zero=True)


def _validate_face_geometry(config: dict[str, Any]) -> None:
    _exact_keys(
        config,
        {
            "model_asset",
            "min_face_detection_confidence",
            "min_face_presence_confidence",
            "face_box_expand",
            "canvas_size",
            "datasets",
        },
        "face_geometry config",
    )
    for key in ("min_face_detection_confidence", "min_face_presence_confidence"):
        value = _positive(config[key], f"face_geometry.{key}", allow_zero=True)
        if value > 1:
            raise ValueError(f"face_geometry.{key} must not exceed one")
    _positive(config["face_box_expand"], "face_geometry.face_box_expand", allow_zero=True)
    _size_pair(config["canvas_size"], "face_geometry.canvas_size")
    datasets = _mapping(config["datasets"], "face_geometry.datasets")
    if not datasets:
        raise ValueError("face_geometry.datasets must not be empty")
    for name, dataset in datasets.items():
        _exact_keys(dataset, {"input_root", "output_root"}, f"face_geometry.datasets.{name}")


def _validate_joint_eval(config: dict[str, Any]) -> None:
    _exact_keys(
        config,
        {
            "experiment",
            "data",
            "anonymized",
            "models",
            "privacy",
            "utility",
            "output",
        },
        "joint_eval config",
    )
    data = _exact_keys(
        config["data"],
        {
            "original_root",
            "manifest",
            "geometry_root",
            "split",
            "missing_geometry",
            "coordinate_space",
            "canvas_size",
        },
        "joint_eval.data",
    )
    _choice(data["split"], {"val", "test"}, "joint_eval.data.split")
    _choice(data["missing_geometry"], {"error", "skip"}, "joint_eval.data.missing_geometry")
    _choice(data["coordinate_space"], {"geometry_canvas"}, "joint_eval.data.coordinate_space")
    _size_pair(data["canvas_size"], "joint_eval.data.canvas_size")
    anonymized = _exact_keys(
        config["anonymized"], {"root", "runs"}, "joint_eval.anonymized"
    )
    if not isinstance(anonymized["runs"], list) or not anonymized["runs"]:
        raise ValueError("joint_eval.anonymized.runs must be a non-empty list")
    if not all(isinstance(value, str) and value for value in anonymized["runs"]):
        raise ValueError("joint_eval.anonymized.runs entries must be non-empty strings")
    if len(set(anonymized["runs"])) != len(anonymized["runs"]):
        raise ValueError("joint_eval.anonymized.runs must not contain duplicates")
    models = _exact_keys(config["models"], {"identity", "expression"}, "joint_eval.models")
    identity = _exact_keys(
        models["identity"], {"config", "checkpoint", "batch_size", "workers"},
        "joint_eval.models.identity",
    )
    expression = _exact_keys(
        models["expression"],
        {"config", "checkpoint", "batch_size", "workers", "tta_horizontal_flip"},
        "joint_eval.models.expression",
    )
    for name, model in (("identity", identity), ("expression", expression)):
        _positive(model["batch_size"], f"joint_eval.models.{name}.batch_size")
        _positive(model["workers"], f"joint_eval.models.{name}.workers", allow_zero=True)
    if not isinstance(expression["tta_horizontal_flip"], bool):
        raise ValueError("joint_eval.models.expression.tta_horizontal_flip must be boolean")
    privacy = _exact_keys(
        config["privacy"], {"far_target", "topk"}, "joint_eval.privacy"
    )
    far_target = _positive(privacy["far_target"], "joint_eval.privacy.far_target")
    if far_target >= 1:
        raise ValueError("joint_eval.privacy.far_target must be below one")
    if (
        not isinstance(privacy["topk"], list)
        or not privacy["topk"]
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in privacy["topk"]
        )
    ):
        raise ValueError("joint_eval.privacy.topk must contain positive integers")
    utility = _exact_keys(
        config["utility"],
        {"confidence_thresholds", "active_class_threshold"},
        "joint_eval.utility",
    )
    thresholds = utility["confidence_thresholds"]
    if not isinstance(thresholds, list) or not thresholds:
        raise ValueError("joint_eval.utility.confidence_thresholds must be a non-empty list")
    for value in thresholds:
        threshold = _positive(
            value, "joint_eval.utility.confidence_thresholds", allow_zero=True
        )
        if threshold > 1:
            raise ValueError("joint_eval.utility.confidence_thresholds must not exceed one")
    active = _positive(
        utility["active_class_threshold"],
        "joint_eval.utility.active_class_threshold",
        allow_zero=True,
    )
    if active > 1:
        raise ValueError("joint_eval.utility.active_class_threshold must not exceed one")
    _exact_keys(config["output"], {"report", "table", "plot"}, "joint_eval.output")


def _validate_quality_eval(config: dict[str, Any]) -> None:
    _exact_keys(
        config,
        {"experiment", "data", "detection", "fid", "runs", "output"},
        "quality_eval config",
    )
    data = _exact_keys(
        config["data"],
        {
            "original_root",
            "manifest",
            "geometry_root",
            "split",
            "missing_geometry",
            "coordinate_space",
            "canvas_size",
            "reference_cache",
        },
        "quality_eval.data",
    )
    _choice(data["split"], {"val", "test"}, "quality_eval.data.split")
    _choice(data["missing_geometry"], {"error", "skip"}, "quality_eval.data.missing_geometry")
    _choice(
        data["coordinate_space"], {"geometry_canvas"}, "quality_eval.data.coordinate_space"
    )
    _size_pair(data["canvas_size"], "quality_eval.data.canvas_size")
    detection = _exact_keys(
        config["detection"],
        {
            "model_asset",
            "min_face_detection_confidence",
            "min_face_presence_confidence",
            "face_box_expand",
            "workers",
            "cache_root",
            "failure_examples",
        },
        "quality_eval.detection",
    )
    for key in ("min_face_detection_confidence", "min_face_presence_confidence"):
        _probability(detection[key], f"quality_eval.detection.{key}")
    _positive(
        detection["face_box_expand"],
        "quality_eval.detection.face_box_expand",
        allow_zero=True,
    )
    _positive_integer(detection["workers"], "quality_eval.detection.workers")
    _positive_integer(
        detection["failure_examples"],
        "quality_eval.detection.failure_examples",
        allow_zero=True,
    )
    fid = _exact_keys(
        config["fid"], {"device", "batch_size", "workers", "mode"}, "quality_eval.fid"
    )
    _positive_integer(fid["batch_size"], "quality_eval.fid.batch_size")
    _positive_integer(fid["workers"], "quality_eval.fid.workers", allow_zero=True)
    _choice(fid["mode"], {"clean"}, "quality_eval.fid.mode")
    runs = config["runs"]
    if not isinstance(runs, list) or not runs:
        raise ValueError("quality_eval.runs must be a non-empty list")
    names: list[str] = []
    for index, value in enumerate(runs):
        run = _exact_keys(
            value,
            {"name", "method", "strength", "root"},
            f"quality_eval.runs[{index}]",
        )
        if not isinstance(run["name"], str) or not run["name"]:
            raise ValueError(f"quality_eval.runs[{index}].name must be a non-empty string")
        names.append(run["name"])
        _choice(
            run["method"], {"gaussian", "mosaic", "cgan", "controlnet", "geoanon"},
            f"quality_eval.runs[{index}].method",
        )
        strength = _positive(
            run["strength"], f"quality_eval.runs[{index}].strength", allow_zero=True
        )
        if run["method"] == "geoanon" and strength != 1:
            raise ValueError("GeoAnon requires full replacement strength=1")
    if len(set(names)) != len(names):
        raise ValueError("quality_eval.runs names must not contain duplicates")
    _exact_keys(config["output"], {"report", "table"}, "quality_eval.output")


def _validate_latency_benchmark(config: dict[str, Any]) -> None:
    _exact_keys(
        config,
        {"experiment", "data", "baselines", "cgan", "benchmark", "output"},
        "latency_benchmark config",
    )
    data = _exact_keys(
        config["data"],
        {"original_root", "manifest", "geometry_root", "split", "missing_geometry"},
        "latency_benchmark.data",
    )
    _choice(
        data["missing_geometry"], {"error", "skip"},
        "latency_benchmark.data.missing_geometry",
    )
    _exact_keys(config["baselines"], {"config"}, "latency_benchmark.baselines")
    cgan = _exact_keys(
        config["cgan"],
        {"config", "checkpoint", "calibration_path", "alpha", "device"},
        "latency_benchmark.cgan",
    )
    _probability(cgan["alpha"], "latency_benchmark.cgan.alpha")
    benchmark = _exact_keys(
        config["benchmark"],
        {
            "samples",
            "warmup_batches",
            "measured_batches",
            "pipeline_batches",
            "batch_sizes",
            "png_compress_level",
        },
        "latency_benchmark.benchmark",
    )
    for key in ("samples", "measured_batches", "pipeline_batches"):
        _positive_integer(benchmark[key], f"latency_benchmark.benchmark.{key}")
    _positive_integer(
        benchmark["warmup_batches"],
        "latency_benchmark.benchmark.warmup_batches",
        allow_zero=True,
    )
    batch_sizes = benchmark["batch_sizes"]
    if not isinstance(batch_sizes, list) or not batch_sizes:
        raise ValueError("latency_benchmark.benchmark.batch_sizes must be a non-empty list")
    for value in batch_sizes:
        _positive_integer(value, "latency_benchmark.benchmark.batch_sizes")
    compression = _positive(
        benchmark["png_compress_level"],
        "latency_benchmark.benchmark.png_compress_level",
        allow_zero=True,
    )
    if compression > 9:
        raise ValueError("latency_benchmark PNG compression must be within [0, 9]")
    _exact_keys(config["output"], {"report", "table"}, "latency_benchmark.output")


def _probability(value: object, context: str) -> float:
    number = _positive(value, context, allow_zero=True)
    if number > 1:
        raise ValueError(f"{context} must not exceed one")
    return number


def _positive_integer(value: object, context: str, *, allow_zero: bool = False) -> int:
    number = _positive(value, context, allow_zero=allow_zero)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{context} must be an integer")
    return int(number)


def _validate_expression_guidance(config: dict[str, Any]) -> None:
    guidance = _mapping(config.get("guidance"), "cgan.guidance")
    positive = {"temperature", "distillation_weight", "privacy_weight", "recovery_weight",
                "privacy_power"}
    if "eye_mouth_weight" in guidance:
        positive.add("eye_mouth_weight")
    _exact_keys(guidance, positive | {"vit_dir", "glint_root", "privacy_margin"}, "cgan.guidance")
    for key in ("vit_dir", "glint_root"):
        if not isinstance(guidance[key], str) or not guidance[key].strip():
            raise ValueError(f"cgan.guidance.{key} must be a non-empty path")
    for key in positive:
        value = _positive(guidance[key], f"cgan.guidance.{key}")
        if not math.isfinite(value):
            raise ValueError(f"cgan.guidance.{key} must be finite")
    if not _probability(guidance["privacy_margin"], "cgan.guidance.privacy_margin") < 1:
        raise ValueError("cgan.guidance.privacy_margin must be below one")
    if config["data"]["canvas_size"] != [256, 256] or config["precision"] != "bf16":
        raise ValueError("Expression guidance requires 256x256 canvases and BF16")
    if config["model"].get("rgb_input", "masked_rgb") != "masked_rgb":
        raise ValueError("Expression guidance requires masked RGB")
    if config["training"].get("selection_metric") != "non_adv_total":
        raise ValueError("Expression guidance requires non-adversarial selection")
    if config["losses"].get("expression_scope") != "alpha_decay":
        raise ValueError("Expression guidance requires decaying contour supervision")
    if config["aux_identity"]["embedding_dim"] != 512 or (
        config["aux_identity"]["input_size"] != [160, 160]
    ):
        raise ValueError("Expression guidance requires the calibrated 160px identity encoder")


def _validate_cgan(config: dict[str, Any]) -> None:
    _exact_keys(
        config,
        {
            "experiment",
            "seed",
            "precision",
            "data",
            "aux_identity",
            "model",
            "training",
            "optimizers",
            "alpha",
            "losses",
            "composition",
            "augmentation",
            "ada",
            "output",
        }
        | ({"aux_au", "guidance"} & config.keys())
        | ({"evaluation"} if "evaluation" in config else set()),
        "cgan config",
    )
    _choice(config["precision"], {"fp16", "bf16"}, "cgan.precision")
    data = _exact_keys(
        config["data"],
        {
            "input_root",
            "manifest",
            "geometry_root",
            "train_split",
            "validation_size",
            "missing_geometry",
            "coordinate_space",
            "canvas_size",
        },
        "cgan.data",
    )
    _positive_integer(data["validation_size"], "cgan.data.validation_size")
    _choice(data["missing_geometry"], {"skip", "error"}, "cgan.data.missing_geometry")
    _choice(data["coordinate_space"], {"geometry_canvas"}, "cgan.data.coordinate_space")
    width, height = _size_pair(data["canvas_size"], "cgan.data.canvas_size")
    if width != height or width % 32:
        raise ValueError("cgan.data.canvas_size must be square and divisible by 32")
    auxiliary = _exact_keys(
        config["aux_identity"],
        {
            "architecture",
            "weights",
            "input_size",
            "embedding_dim",
            "calibration_path",
            "negative_pairs",
            "proxy_count",
            "kmeans_batch_size",
        },
        "cgan.aux_identity",
    )
    _choice(
        auxiliary["architecture"],
        {"inception_resnet_v1"},
        "cgan.aux_identity.architecture",
    )
    if "aux_au" in config:
        au = _exact_keys(
            config["aux_au"],
            {"architecture", "checkpoint", "checkpoint_sha256"},
            "cgan.aux_au",
        )
        _choice(au["architecture"], {"libreface_repvgg_a0"}, "cgan.aux_au.architecture")
        if not isinstance(au["checkpoint"], str) or not au["checkpoint"].strip():
            raise ValueError("cgan.aux_au.checkpoint must be a non-empty path")
        if not isinstance(au["checkpoint_sha256"], str) or not re.fullmatch(
            r"[0-9a-f]{64}", au["checkpoint_sha256"]
        ):
            raise ValueError("cgan.aux_au.checkpoint_sha256 must be a lowercase SHA-256")
    _choice(auxiliary["weights"], {"casia-webface"}, "cgan.aux_identity.weights")
    aux_width, aux_height = _size_pair(auxiliary["input_size"], "cgan.aux_identity.input_size")
    if aux_width != aux_height:
        raise ValueError("cgan.aux_identity.input_size must be square")
    for key in ("embedding_dim", "negative_pairs", "proxy_count", "kmeans_batch_size"):
        _positive_integer(auxiliary[key], f"cgan.aux_identity.{key}")
    model = _exact_keys(
        config["model"],
        {
            "generator",
            "generator_base_channels",
            "condition_dim",
            "discriminator",
            "discriminator_base_channels",
            "discriminator_layers",
        } | ({"rgb_input", "skip_gate", "rgb_semantic_channels"} & config["model"].keys()),
        "cgan.model",
    )
    if "rgb_input" in model:
        _choice(model["rgb_input"], {"masked_rgb", "full_rgb"}, "cgan.model.rgb_input")
    if "skip_gate" in model:
        _choice(model["skip_gate"], {"none", "alpha_inner_face"}, "cgan.model.skip_gate")
    if model.get("skip_gate", "none") != "none" and model.get("rgb_input") != "full_rgb":
        raise ValueError("Inner-face skip gating requires full RGB input")
    if model.get("rgb_input") == "full_rgb" and "evaluation" not in config:
        raise ValueError("Full RGB input requires the shared evaluation protocol")
    _choice(
        model["generator"],
        {
            "conditional_unet_adain", "conditional_unet_adain_au",
            "conditional_unet_adain_au_spatial",
            "conditional_unet_structure_rgb_au",
            "conditional_unet_expression_scale",
        },
        "cgan.model.generator",
    )
    split_rgb = model["generator"] == "conditional_unet_structure_rgb_au"
    if model["generator"] == "conditional_unet_expression_scale":
        _validate_expression_guidance(config)
    elif "guidance" in config:
        raise ValueError("cgan.guidance requires the expression-scale generator")
    if split_rgb:
        _positive_integer(model.get("rgb_semantic_channels"), "cgan.model.rgb_semantic_channels")
        if model.get("rgb_input") != "full_rgb" or model.get("skip_gate", "none") != "none":
            raise ValueError("Separated RGB requires full RGB input and ungated structure skips")
        if config["losses"].get("expression_scope") != "alpha_zero":
            raise ValueError("Separated RGB requires alpha_zero Sobel supervision")
        if config["losses"].get("push_mode") != "continuous_linear":
            raise ValueError("Separated RGB requires continuous identity push")
        if config["training"].get("selection_metric") != "non_adv_total":
            raise ValueError("Separated RGB requires non-adversarial selection")
        if "diagnostic_gate" not in config["training"]:
            raise ValueError("Separated RGB requires an early diagnostic gate")
    elif "rgb_semantic_channels" in model:
        raise ValueError("RGB semantic channels require the separated RGB generator")
    if split_rgb or model["generator"] in {
        "conditional_unet_adain_au", "conditional_unet_adain_au_spatial",
        "conditional_unet_expression_scale",
    }:
        if "aux_au" not in config or "evaluation" not in config:
            raise ValueError("AU-conditioned cGAN requires aux_au and evaluation")
        if "expression_scope" not in config["losses"]:
            raise ValueError("AU-conditioned cGAN requires explicit losses.expression_scope")
    if "evaluation" in config:
        evaluation = _exact_keys(
            config["evaluation"], {"protocol", "proxy_seed"}, "cgan.evaluation"
        )
        _choice(evaluation["protocol"], {"all_alphas_path_proxy_v1"}, "cgan.evaluation.protocol")
        _positive_integer(evaluation["proxy_seed"], "cgan.evaluation.proxy_seed", allow_zero=True)
    _choice(model["discriminator"], {"spectral_patchgan"}, "cgan.model.discriminator")
    for key in (
        "generator_base_channels",
        "condition_dim",
        "discriminator_base_channels",
        "discriminator_layers",
    ):
        _positive_integer(model[key], f"cgan.model.{key}")
    training = _exact_keys(
        config["training"],
        {"epochs", "batch_size", "validation_batch_size", "workers", "gradient_clip_norm"}
        | ({"selection_metric", "diagnostic_gate"} & config["training"].keys()),
        "cgan.training",
    )
    for key in ("epochs", "batch_size", "validation_batch_size"):
        _positive_integer(training[key], f"cgan.training.{key}")
    _positive_integer(training["workers"], "cgan.training.workers", allow_zero=True)
    _positive(training["gradient_clip_norm"], "cgan.training.gradient_clip_norm")
    if "selection_metric" in training:
        _choice(training["selection_metric"], {"total", "non_adv_total"}, "cgan.selection_metric")
    if "diagnostic_gate" in training:
        gate = _exact_keys(
            training["diagnostic_gate"],
            {"epoch", "baseline_config", "max_mid_source_cosine", "max_high_au_ratio"},
            "cgan.training.diagnostic_gate",
        )
        _positive_integer(gate["epoch"], "cgan.diagnostic_gate.epoch")
        if gate["epoch"] >= training["epochs"]:
            raise ValueError("Diagnostic gate must precede the final epoch")
        if not isinstance(gate["baseline_config"], str) or not gate["baseline_config"].strip():
            raise ValueError("Diagnostic gate requires a baseline config path")
        _probability(gate["max_mid_source_cosine"], "cgan.diagnostic_gate.max_mid_source_cosine")
        ratio = _positive(gate["max_high_au_ratio"], "cgan.diagnostic_gate.max_high_au_ratio")
        if not math.isfinite(ratio) or ratio < 1:
            raise ValueError("Diagnostic AU ratio must be finite and at least one")
        if "evaluation" not in config or config["output"]["alphas"] != [0., .5, 1.]:
            raise ValueError("Diagnostic gate requires shared three-alpha validation")
    optimizers = _exact_keys(
        config["optimizers"], {"generator", "discriminator"}, "cgan.optimizers"
    )
    for name in ("generator", "discriminator"):
        optimizer = _exact_keys(
            optimizers[name], {"name", "lr", "betas", "weight_decay"}, f"cgan.optimizers.{name}"
        )
        _choice(optimizer["name"], {"adam"}, f"cgan.optimizers.{name}.name")
        _positive(optimizer["lr"], f"cgan.optimizers.{name}.lr")
        _positive(
            optimizer["weight_decay"],
            f"cgan.optimizers.{name}.weight_decay",
            allow_zero=True,
        )
        betas = optimizer["betas"]
        if not isinstance(betas, list) or len(betas) != 2:
            raise ValueError(f"cgan.optimizers.{name}.betas must contain two values")
        for beta in betas:
            if _probability(beta, f"cgan.optimizers.{name}.betas") >= 1:
                raise ValueError(f"cgan.optimizers.{name}.betas must be below one")
    alpha = _exact_keys(config["alpha"], {"zero_probability", "one_probability"}, "cgan.alpha")
    endpoint_probability = _probability(
        alpha["zero_probability"], "cgan.alpha.zero_probability"
    ) + _probability(alpha["one_probability"], "cgan.alpha.one_probability")
    if endpoint_probability > 1:
        raise ValueError("cgan alpha endpoint probabilities must not sum above one")
    losses = _exact_keys(
        config["losses"],
        {
            "adversarial_weight",
            "identity_weight",
            "expression_weight",
            "reconstruction_weight",
            "push_weight",
        }
        | ({"au_weight"} if "aux_au" in config else set())
        | ({"expression_scope"} if "expression_scope" in config["losses"] else set())
        | ({"push_mode"} if "push_mode" in config["losses"] else set())
        | (
            {"expression_decay"}
            if config["losses"].get("expression_scope") == "alpha_decay"
            else set()
        ),
        "cgan.losses",
    )
    for key, value in losses.items():
        if key == "push_mode":
            _choice(value, {"endpoint", "continuous_linear", "condition_cosine"},
                    "cgan.losses.push_mode")
            if value == "condition_cosine" and "guidance" not in config:
                raise ValueError("Condition cosine push requires the expression-scale generator")
        elif key == "expression_scope":
            _choice(value, {"all", "alpha_zero", "alpha_decay"}, "cgan.losses.expression_scope")
        elif key == "expression_decay":
            decay = _exact_keys(value, {"minimum_weight", "power"}, "cgan.losses.expression_decay")
            for field, setting in decay.items():
                number = _positive(
                    setting, f"cgan.losses.expression_decay.{field}", allow_zero=True
                )
                if not math.isfinite(number):
                    raise ValueError(f"cgan.losses.expression_decay.{field} must be finite")
        else:
            number = _positive(value, f"cgan.losses.{key}", allow_zero=True)
            if not math.isfinite(number):
                raise ValueError(f"cgan.losses.{key} must be finite")
    if losses.get("push_mode") == "condition_cosine" and losses["push_weight"] <= 0:
        raise ValueError("Condition cosine push requires a positive push_weight")
    if losses.get("expression_scope") == "alpha_decay":
        decay = losses["expression_decay"]
        if (
            losses["expression_weight"] <= 0
            or decay["minimum_weight"] > losses["expression_weight"]
        ):
            raise ValueError("cgan.losses.expression_decay minimum must not exceed positive weight")
        if decay["power"] < 1:
            raise ValueError("cgan.losses.expression_decay.power must be at least one")
    if "aux_au" in config:
        au_weight = _positive(losses["au_weight"], "cgan.losses.au_weight")
        if not math.isfinite(au_weight):
            raise ValueError("cgan.losses.au_weight must be finite")
    composition = _exact_keys(
        config["composition"],
        {"align_color", "mask_feather_radius", "contour_dilation"},
        "cgan.composition",
    )
    if not isinstance(composition["align_color"], bool):
        raise ValueError("cgan.composition.align_color must be boolean")
    _positive(
        composition["mask_feather_radius"],
        "cgan.composition.mask_feather_radius",
        allow_zero=True,
    )
    _positive_integer(
        composition["contour_dilation"], "cgan.composition.contour_dilation", allow_zero=True
    )
    augmentation = _exact_keys(
        config["augmentation"], {"horizontal_flip_probability"}, "cgan.augmentation"
    )
    _probability(
        augmentation["horizontal_flip_probability"],
        "cgan.augmentation.horizontal_flip_probability",
    )
    ada = _exact_keys(
        config["ada"],
        {
            "statistic",
            "initial_probability",
            "maximum_probability",
            "target",
            "interval",
            "speed_kimg",
            "brightness",
            "contrast",
        },
        "cgan.ada",
    )
    _choice(
        ada["statistic"],
        {"image_mean_real_logit_sign"},
        "cgan.ada.statistic",
    )
    for key in (
        "initial_probability",
        "maximum_probability",
        "brightness",
        "contrast",
    ):
        _probability(ada[key], f"cgan.ada.{key}")
    target = ada["target"]
    if isinstance(target, bool) or not isinstance(target, (int, float)):
        raise ValueError("cgan.ada.target must be numeric")
    if not -1.0 <= float(target) <= 1.0:
        raise ValueError("cgan.ada.target must be within [-1, 1]")
    if float(ada["initial_probability"]) > float(ada["maximum_probability"]):
        raise ValueError("cgan.ada.initial_probability must not exceed maximum_probability")
    _positive_integer(ada["interval"], "cgan.ada.interval", allow_zero=True)
    _positive(ada["speed_kimg"], "cgan.ada.speed_kimg")
    output = _exact_keys(
        config["output"],
        {"checkpoint_dir", "inference_root", "alphas", "png_compress_level"},
        "cgan.output",
    )
    alphas = output["alphas"]
    if not isinstance(alphas, list) or not alphas:
        raise ValueError("cgan.output.alphas must be a non-empty list")
    for value in alphas:
        _probability(value, "cgan.output.alphas")
    if len(set(float(value) for value in alphas)) != len(alphas):
        raise ValueError("cgan.output.alphas must not contain duplicates")
    compression = _positive(
        output["png_compress_level"], "cgan.output.png_compress_level", allow_zero=True
    )
    if compression > 9:
        raise ValueError("cgan.output.png_compress_level must be within [0, 9]")


def _validate_controlnet(config: dict[str, Any]) -> None:
    _exact_keys(
        config,
        {
            "experiment",
            "seed",
            "precision",
            "data",
            "model",
            "training",
            "optimizer",
            "sampling",
            "composition",
            "output",
        },
        "controlnet config",
    )
    _choice(config["precision"], {"fp16", "bf16"}, "controlnet.precision")
    data = _exact_keys(
        config["data"],
        {
            "input_root",
            "manifest",
            "geometry_root",
            "train_split",
            "validation_size",
            "missing_geometry",
            "coordinate_space",
            "canvas_size",
            "diffusion_size",
        } | ({"condition_mode"} & config["data"].keys()),
        "controlnet.data",
    )
    _choice(data.get("condition_mode", "contour"), {"contour", "organs"},
            "controlnet.data.condition_mode")
    _positive_integer(data["validation_size"], "controlnet.data.validation_size")
    _choice(data["missing_geometry"], {"skip", "error"}, "controlnet.data.missing_geometry")
    _choice(
        data["coordinate_space"], {"geometry_canvas"}, "controlnet.data.coordinate_space"
    )
    canvas_width, canvas_height = _size_pair(
        data["canvas_size"], "controlnet.data.canvas_size"
    )
    diffusion_width, diffusion_height = _size_pair(
        data["diffusion_size"], "controlnet.data.diffusion_size"
    )
    if canvas_width != canvas_height or diffusion_width != diffusion_height:
        raise ValueError("controlnet image sizes must be square")
    if diffusion_width % 8:
        raise ValueError("controlnet.data.diffusion_size must be divisible by 8")
    model = _exact_keys(
        config["model"],
        {
            "pretrained_model_path",
            "prompt",
            "negative_prompt",
            "conditioning_channels",
        } | ({"init_controlnet"} & config["model"].keys()),
        "controlnet.model",
    )
    for key in ("pretrained_model_path", "prompt", "negative_prompt"):
        if not isinstance(model[key], str) or (key != "negative_prompt" and not model[key]):
            raise ValueError(f"controlnet.model.{key} must be a valid string")
    if "init_controlnet" in model and (
        not isinstance(model["init_controlnet"], str) or not model["init_controlnet"].strip()
    ):
        raise ValueError("controlnet.model.init_controlnet must be a nonempty weights path")
    if model["conditioning_channels"] != 3:
        raise ValueError("controlnet.model.conditioning_channels must be 3")
    _positive_integer(model["conditioning_channels"], "controlnet.model.conditioning_channels")
    training = _exact_keys(
        config["training"],
        {
            "epochs",
            "batch_size",
            "validation_batch_size",
            "workers",
            "gradient_accumulation_steps",
            "gradient_clip_norm",
            "gradient_checkpointing",
            "caption_dropout_probability",
            "inner_face_loss_weight",
            "validation_batches",
        },
        "controlnet.training",
    )
    for key in ("epochs", "batch_size", "validation_batch_size", "gradient_accumulation_steps"):
        _positive_integer(training[key], f"controlnet.training.{key}")
    for key in ("workers", "validation_batches"):
        _positive_integer(training[key], f"controlnet.training.{key}", allow_zero=True)
    _positive(training["gradient_clip_norm"], "controlnet.training.gradient_clip_norm")
    _positive(
        training["inner_face_loss_weight"],
        "controlnet.training.inner_face_loss_weight",
        allow_zero=True,
    )
    _probability(
        training["caption_dropout_probability"],
        "controlnet.training.caption_dropout_probability",
    )
    if not isinstance(training["gradient_checkpointing"], bool):
        raise ValueError("controlnet.training.gradient_checkpointing must be boolean")
    optimizer = _exact_keys(
        config["optimizer"],
        {"name", "lr", "betas", "weight_decay", "warmup_steps"},
        "controlnet.optimizer",
    )
    _choice(optimizer["name"], {"adamw"}, "controlnet.optimizer.name")
    _positive(optimizer["lr"], "controlnet.optimizer.lr")
    _positive(optimizer["weight_decay"], "controlnet.optimizer.weight_decay", allow_zero=True)
    _positive_integer(
        optimizer["warmup_steps"], "controlnet.optimizer.warmup_steps", allow_zero=True
    )
    betas = optimizer["betas"]
    if not isinstance(betas, list) or len(betas) != 2:
        raise ValueError("controlnet.optimizer.betas must contain two values")
    for beta in betas:
        if _probability(beta, "controlnet.optimizer.betas") >= 1:
            raise ValueError("controlnet.optimizer.betas values must be below one")
    sampling = _exact_keys(
        config["sampling"],
        {
            "scheduler",
            "num_inference_steps",
            "guidance_scale",
            "controlnet_conditioning_scale",
            "eta",
            "strengths",
        } | ({"control_guidance_end"} if "control_guidance_end" in config["sampling"] else set()),
        "controlnet.sampling",
    )
    control_end = sampling.get("control_guidance_end", 1.0)
    if (isinstance(control_end, bool) or not isinstance(control_end, (int, float))
            or not math.isfinite(control_end) or not 0 < control_end <= 1):
        raise ValueError("controlnet.sampling.control_guidance_end must be within (0, 1]")
    _choice(sampling["scheduler"], {"ddim"}, "controlnet.sampling.scheduler")
    _positive_integer(
        sampling["num_inference_steps"], "controlnet.sampling.num_inference_steps"
    )
    _positive(sampling["guidance_scale"], "controlnet.sampling.guidance_scale")
    _positive(
        sampling["controlnet_conditioning_scale"],
        "controlnet.sampling.controlnet_conditioning_scale",
        allow_zero=True,
    )
    _positive(sampling["eta"], "controlnet.sampling.eta", allow_zero=True)
    strengths = sampling["strengths"]
    if not isinstance(strengths, list) or not strengths:
        raise ValueError("controlnet.sampling.strengths must be a non-empty list")
    for value in strengths:
        _probability(value, "controlnet.sampling.strengths")
    if len(set(float(value) for value in strengths)) != len(strengths):
        raise ValueError("controlnet.sampling.strengths must not contain duplicates")
    composition = _exact_keys(
        config["composition"],
        {"align_color", "mask_feather_radius", "contour_dilation"},
        "controlnet.composition",
    )
    if data.get("condition_mode") == "organs" and composition["contour_dilation"] != 0:
        raise ValueError("Organ conditioning requires zero contour_dilation")
    if not isinstance(composition["align_color"], bool):
        raise ValueError("controlnet.composition.align_color must be boolean")
    _positive(
        composition["mask_feather_radius"],
        "controlnet.composition.mask_feather_radius",
        allow_zero=True,
    )
    _positive_integer(
        composition["contour_dilation"],
        "controlnet.composition.contour_dilation",
        allow_zero=True,
    )
    output = _exact_keys(
        config["output"],
        {"checkpoint_dir", "inference_root", "png_compress_level"},
        "controlnet.output",
    )
    compression = _positive(
        output["png_compress_level"],
        "controlnet.output.png_compress_level",
        allow_zero=True,
    )
    if compression > 9:
        raise ValueError("controlnet.output.png_compress_level must be within [0, 9]")


def _validate_geoanon(config: dict[str, Any]) -> None:
    paths = {"asset_root", "base_model", "proxy_bank", "geometry_cache"}
    _exact_keys(config, paths | {"backend", "proxy_count", "seed", "steps", "guidance_scale",
                                 "dilation_px", "feather_px"}, "geoanon")
    _choice(config["backend"], {"geoanon"}, "geoanon.backend")
    for key in paths:
        if not isinstance(config[key], str) or not config[key].strip():
            raise ValueError(f"geoanon.{key} must be a path")
    for key in ("proxy_count", "steps", "dilation_px", "feather_px", "seed"):
        _positive_integer(config[key], f"geoanon.{key}", allow_zero=key == "seed")
    if not 32 <= config["proxy_count"] <= 64 or config["seed"] > 2**32 - 1024:
        raise ValueError("Invalid GeoAnon proxy bank size or seed")
    scale = _positive(config["guidance_scale"], "geoanon.guidance_scale")
    if not math.isfinite(scale) or scale <= 1:
        raise ValueError("GeoAnon requires classifier-free guidance > 1")


def _validate_external_eval(config: dict[str, Any]) -> None:
    _exact_keys(config, {"workers", "evaluators", "joint_configs"}, "external_eval")
    _positive_integer(config["workers"], "workers", allow_zero=True)
    models = _mapping(config["evaluators"], "evaluators")
    if not models:
        raise ValueError("At least one evaluator is required")
    for name, spec in models.items():
        _choice(name, {"scratch", "pretrained", "emotieff", "poster", "pyfeat"}, "evaluator")
        required = {"checkpoint", "sha256"}
        if name in {"scratch", "pretrained"}:
            required.add("config")
        if name == "poster":
            required.update({"ir50", "landmarks", "ir50_sha256", "landmarks_sha256"})
        spec = _exact_keys(spec, required | {"batch_size"}, name)
        _positive_integer(spec["batch_size"], name + ".batch_size")
        for key in required:
            if not isinstance(spec[key], str) or not spec[key].strip():
                raise ValueError(f"{name}.{key} must be a nonempty string")
        checksums = [spec[k] for k in required if k.endswith("sha256")]
        if any(not re.fullmatch(r"[a-f0-9]{64}", value) for value in checksums):
            raise ValueError(f"Invalid {name} checkpoint SHA256")
    sources = config["joint_configs"]
    if (not isinstance(sources, list) or not sources
            or not all(isinstance(p, str) and p.endswith(".yaml") for p in sources)
            or len(set(sources)) != len(sources)):
        raise ValueError("joint_configs must list unique YAML paths")


_VALIDATORS = {
    "data": _validate_data,
    "face_id": _validate_face_id,
    "fer": _validate_fer,
    "ferplus": _validate_ferplus,
    "baseline": _validate_baseline,
    "face_geometry": _validate_face_geometry,
    "joint_eval": _validate_joint_eval,
    "external_eval": _validate_external_eval,
    "quality_eval": _validate_quality_eval,
    "latency_benchmark": _validate_latency_benchmark,
    "cgan": _validate_cgan,
    "controlnet": _validate_controlnet,
    "geoanon": _validate_geoanon,
}


def load_runtime_config(path: str | Path, kind: RuntimeConfigKind) -> dict[str, Any]:
    """Load and strictly validate a runtime config, rejecting silently ignored fields."""
    config = load_yaml(path)
    _VALIDATORS[kind](config)
    return config


def project_path(value: str | Path, project_root: str | Path | None = None) -> Path:
    """Resolve a project-relative path without depending on the caller's cwd."""
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    root = Path(project_root) if project_root else Path(__file__).resolve().parents[3]
    return (root / path).resolve()
