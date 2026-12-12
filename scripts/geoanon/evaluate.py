"""Build paired evaluation views and score final PNGs with the frozen project protocol."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from PIL import Image

from facial_recog.cli.eval_joint import _eligible_records, _validate_run
from facial_recog.core.config import load_runtime_config
from facial_recog.datasets.manifest import selected_indices
from facial_recog.datasets.transforms import align_five_points
from facial_recog.evaluation.external_models import build_evaluator, digest
from facial_recog.evaluation.privacy import closed_set_topk, paired_cosine
from facial_recog.evaluation.utility import expression_consistency
from facial_recog.models.face_id import FaceIdentityArcFaceModel
from facial_recog.preprocessing.face_geometry import (
    MediaPipeFaceLandmarker,
    geometry_from_landmarks,
)

JOINT = "configs/eval/joint_geoanon_v1.yaml"
BASELINES = {
    "cgan_v6": ("configs/eval/joint_val_v6_best.yaml", "cgan_alpha1"),
    "controlnet": ("configs/eval/joint_controlnet_sampling_cfg4p5.yaml", "controlnet_strength0p8"),
}
HISTORY = Path("outputs/reports/val/m3_external_v2")


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def prepare_v2(args, inputs, expected, indices):
    from facial_recog.models.anonymizer.compatibility import validate_plan

    plan = read(args.v2_plan)
    if not args.selection or digest(args.selection) != plan["selection_sha256"]:
        raise ValueError("Wrong paired source selection")
    banks = [
        load_runtime_config(f"configs/anonymizer/geoanon_v{i}.yaml", "geoanon") for i in (1, 2)
    ]
    for k in banks[0].keys() - {"proxy_bank", "proxy_count"}:
        if banks[0][k] != banks[1][k]:
            raise ValueError(f"Non-bank generation setting changed: {k}")
    folders = {
        "A_v1": Path("outputs/val/anonymized/geoanon_v1/paired/geoanon_null"),
        "B_random": args.images / "random/geoanon_null",
        "C_compatible": args.images / "compatible/geoanon_null",
    }
    runs = {}
    for name, folder in folders.items():
        m = _validate_run(folder, expected, require_exact_subset=True, canvas_size=(256, 256))
        version = 1 if name == "A_v1" else 2
        bank = Path(banks[version - 1]["proxy_bank"]) / "manifest.json"
        if (
            m["appearance_mode"] != "null"
            or m["bank_sha256"] != digest(bank)
            or m["config_sha256"] != digest(f"configs/anonymizer/geoanon_v{version}.yaml")
            or [row["full_index"] for row in m["items"]] != indices
        ):
            raise ValueError(f"Generation provenance differs: {name}")
        runs[name] = m
        (inputs / name).symlink_to(folder.resolve(), target_is_directory=True)
    a, b, c = runs.values()
    if c["plan_sha256"] != digest(args.v2_plan):
        raise ValueError("Selector plan changed")
    for k in ("backend_sha256", "assets", "input_manifest_sha256"):
        if not a[k] == b[k] == c[k]:
            raise ValueError(f"Shared generation setting changed: {k}")
    meta = read(bank)["items"]
    choices = validate_plan(
        plan,
        zip(indices, (r.path for r in expected), strict=True),
        [(proxy, None) for proxy in meta],
        c,
    )
    for left, random, compatible in zip(a["items"], b["items"], c["items"], strict=True):
        for k in ("input", "source_geometry_digest", "seed"):
            if not left[k] == random[k] == compatible[k]:
                raise ValueError(f"Pair mismatch: {k}")
        row = choices[left["full_index"]]
        selected = row["selected"]
        baseline = meta[int(np.random.default_rng(left["seed"]).integers(len(meta)))]
        if (
            random["proxy"] != baseline["proxy"]
            or random["proxy_seed"] != baseline["seed"]
            or row["random_proxy"] != random["proxy"]
            or row["source_geometry_digest"] != left["source_geometry_digest"]
            or compatible["selection"] != selected
            or compatible["proxy"] != selected["proxy"]
            or compatible["proxy_seed"] != selected["proxy_seed"]
        ):
            raise ValueError("Rendered proxies differ from the pre-generation choices")
    return list(folders)


def prepare_v1(args, inputs, expected, indices, config, records):
    runs = []
    for mode in args.modes:
        name = f"geoanon_{mode}"
        folder = (args.images / name).resolve()
        manifest = _validate_run(
            folder, expected, require_exact_subset=True, canvas_size=(256, 256)
        )
        if [i["full_index"] for i in manifest["items"]] != list(indices):
            raise ValueError("GeoAnon indices differ from selection")
        (inputs / name).symlink_to(folder, target_is_directory=True)
        runs.append(name)
    if len(runs) == 2:
        left, right = [read(inputs / r / "manifest.json") for r in runs]
        for k in ("assets", "config_sha256", "bank_sha256", "input_manifest_sha256"):
            if left[k] != right[k]:
                raise ValueError(f"Paired generation provenance differs: {k}")
        for a, b in zip(left["items"], right["items"], strict=True):
            if any(
                a[k] != b[k] for k in ("input", "seed", "proxy", "proxy_seed", "control_sha256")
            ):
                raise ValueError("Paired proxy or diffusion seed differs")
    for name, (cfg, run) in BASELINES.items():
        reference = load_runtime_config(cfg, "joint_eval")
        if any(reference[k] != config[k] for k in ("data", "models", "privacy", "utility")):
            raise ValueError("Historical evaluator protocol differs")
        folder = Path(reference["anonymized"]["root"]) / run
        history = _validate_run(folder, records, require_exact_subset=True, canvas_size=(256, 256))
        rows = {r["input"]: r for r in history["items"] if r["status"] == "ok"}
        chosen = []
        target = inputs / name
        for record in expected:
            item = rows[record.path]
            output = Path(record.path).with_suffix(".png")
            if item["output"] != str(output):
                raise ValueError("Historical output mapping differs")
            (target / output.parent).mkdir(parents=True, exist_ok=True)
            (target / output).symlink_to((folder / output).resolve())
            chosen.append(item)
        write(
            target / "manifest.json",
            {
                **history,
                "items": chosen,
                "count": len(chosen),
                "selected_count": len(chosen),
                "parent_manifest_sha256": digest(folder / "manifest.json"),
            },
        )
        runs.append(name)
    return runs


def prepare(args, records, indices, config):
    report = args.report
    report.mkdir(parents=True, exist_ok=False)
    inputs = report / "inputs"
    inputs.mkdir()
    expected = [records[i] for i in indices]
    if args.v2_plan:
        runs = prepare_v2(args, inputs, expected, indices)
    else:
        runs = prepare_v1(args, inputs, expected, indices, config, records)
    config["anonymized"] = dict(root=str(inputs), runs=runs)
    config["output"] = {k: str(report / Path(v).name) for k, v in config["output"].items()}
    (report / "joint.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    subset = ["--selection", str(args.selection)] if args.selection else []
    for module, options in [
        ("eval_joint", ["--predictions", str(report / "joint.npz")]),
        ("eval_au", ["--output", str(report / "au.json")]),
    ]:
        subprocess.run(
            [
                sys.executable,
                "-m",
                f"facial_recog.cli.{module}",
                "--config",
                str(report / "joint.yaml"),
                *subset,
                *options,
            ],
            check=True,
        )


@torch.inference_mode()
def redetect(folder, records, original_features, threshold, model, size, detector):
    indices, chips, features, failures = [], [], [], []
    for index, record in enumerate(records):
        with Image.open(folder / Path(record.path).with_suffix(".png")) as image:
            rgb = np.asarray(image.convert("RGB"))
        lm = detector.detect(rgb)
        if lm is None:
            failures.append(dict(input=record.path, reason="no_face"))
        else:
            g = geometry_from_landmarks(lm, (256, 256))
            chip = align_five_points(rgb, g.five_points, size)
            indices.append(index)
            chips.append(chip)
        if chips and (len(chips) == 64 or index + 1 == len(records)):
            x = torch.from_numpy(np.stack(chips)).permute(0, 3, 1, 2).cuda().float()
            features.append(model.embed(x.div_(255).sub_(0.5).div_(0.5)).cpu().numpy())
            chips.clear()
    detected = len(indices)
    cos = np.array([], dtype=float)
    metrics = {}
    if detected:
        probes = np.concatenate(features)
        cos = paired_cosine(original_features[indices], probes)
        gallery = model.head.weight.detach().cpu().numpy()
        metrics = closed_set_topk(
            probes, [records[i].label for i in indices], gallery, np.arange(len(gallery))
        )
    return dict(
        attempted=len(records),
        detected=detected,
        failures=failures,
        failure_rate=len(failures) / len(records),
        cosine=cos.tolist(),
        indices=indices,
        tar_detected=float((cos >= threshold).mean()) if detected else None,
        verified_over_all=float((cos >= threshold).sum() / len(records)),
        **metrics,
    )


def score(args, full, indices):
    # POSTER++ requires the historical vendored timm only in this subprocess.
    sys.path.insert(0, str(Path("scripts/eval/external").resolve()))
    from run import CONFIG, Faces, shard

    cfg = load_runtime_config(CONFIG, "external_eval")
    report = args.report
    joint = read(report / "joint.json")
    threshold = joint["far_calibration"]["threshold"]
    if (
        threshold
        != read("outputs/reports/val/controlnet_v1/baseline/joint.json")["far_calibration"][
            "threshold"
        ]
    ):
        raise ValueError("Frozen M1 FAR threshold differs")
    base = load_runtime_config(report / "joint.yaml", "joint_eval")
    runtime = base["models"]["identity"]
    identity = load_runtime_config(runtime["config"], "face_id")
    c = identity["model"]
    if c["normalization"] != "arcface":
        raise ValueError("Expected scratch M1 normalization")
    model = FaceIdentityArcFaceModel(
        embedding_dim=c["embedding_dim"],
        num_classes=c["num_classes"],
        scale=identity["loss"]["scale"],
        margin=identity["loss"]["margin"],
    )
    model.load_state_dict(
        torch.load(runtime["checkpoint"], map_location="cpu", weights_only=False)["model"]
    )
    model.eval().cuda().requires_grad_(False)
    references = HISTORY / "predictions/pins_val.npz"
    if (
        digest(references)
        != read(HISTORY / "completion.json")["product_sha256"]["predictions/pins_val.npz"]
    ):
        raise ValueError("Frozen original M3 predictions differ")
    records = [full[i] for i in indices]
    with np.load(references) as f:
        np.testing.assert_array_equal(f["paths"], [r.path for r in full])
        np.testing.assert_array_equal(f["labels"], [r.label for r in full])
        original = {n: f[n + "_fer"][indices] for n in cfg["evaluators"]}
        boxes = f["boxes"][indices]
    with np.load(report / "joint.npz") as f:
        np.testing.assert_array_equal(f["paths"], [r.path for r in records])
        original_features = f["original_features"]
    models = {n: build_evaluator(n, spec) for n, spec in cfg["evaluators"].items()}
    results = {}
    geom = Path(base["data"]["geometry_root"])
    det = load_runtime_config("configs/preprocess/face_geometry.yaml", "face_geometry")
    with MediaPipeFaceLandmarker(
        det["model_asset"],
        min_face_detection_confidence=det["min_face_detection_confidence"],
        min_face_presence_confidence=det["min_face_presence_confidence"],
    ) as detector:
        for name in base["anonymized"]["runs"]:
            folder = report / "inputs" / name
            ds = Faces(records, folder, geometry=geom, boxes=boxes, anonymous=True)
            anon = shard(name, ds, models, cfg, digest(folder / "manifest.json"), report_dir=report)
            m3 = {}
            for n in models:
                metrics = expression_consistency(original[n], anon[n + "_fer"])
                m3[n] = {
                    k: metrics[k] for k in ("ecr", "macro_ecr", "per_original_predicted_class_ecr")
                }
            torch.backends.cudnn.allow_tf32 = True
            aligned = redetect(
                folder, records, original_features, threshold, model, c["input_size"][0], detector
            )
            results[name] = dict(m3=m3, redetected=aligned)
    write(
        report / "five_m3_redetected.json",
        dict(
            threshold=threshold,
            samples=len(records),
            m1_checkpoint_sha256=digest(runtime["checkpoint"]),
            results=results,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--modes", choices=["null", "donor"], nargs="+")
    source.add_argument("--v2-plan", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    config = load_runtime_config(JOINT, "joint_eval")
    data = config["data"]
    full, _ = _eligible_records(
        Path(data["manifest"]), Path(data["geometry_root"]), "val", "skip", None
    )
    indices = selected_indices(args.selection, full) if args.selection else list(range(len(full)))
    torch.set_num_threads(2)
    cv2.setNumThreads(0)
    if args.score:
        score(args, full, indices)
    else:
        prepare(args, full, indices, config)
        assets = "/root/autodl-tmp/m3_external_assets"
        env = dict(
            os.environ, PYTHONPATH=f"{Path('src').resolve()}:{assets}/vendor_v2:{assets}/timm0916"
        )
        subprocess.run([sys.executable, *sys.argv, "--score"], env=env, check=True)


if __name__ == "__main__":
    main()
