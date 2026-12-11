"""Run from the project root. Immutable shards permit restart at each run boundary."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from facial_recog.cli.eval_joint import _validate_run
from facial_recog.core.config import load_runtime_config
from facial_recog.datasets.manifest import read_manifest
from facial_recog.datasets.transforms import clip_box
from facial_recog.evaluation.classification import classification_report
from facial_recog.evaluation.external_models import (
    CLASSES,
    EmotiEff,
    Poster,
    PyFeat,
    build_evaluator,
    crops,
    digest,
)
from facial_recog.preprocessing.face_geometry import (
    load_geometry,
    source_image_to_canvas,
    source_to_canvas_box,
)

CONFIG = Path("configs/eval/external_val.yaml")
REPORT = Path("outputs/reports/val/m3_external_v2")
DUAL = Path("outputs/reports/validation/cgan_m3_evaluator_comparison/val")


def atomic(path, writer):
    """Publish complete new files only, including on interruption."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as stream:
        writer(stream)
        stream.flush()
        os.link(stream.name, path)


def save(path, value):
    atomic(
        path,
        lambda f: f.write(
            json.dumps(value, ensure_ascii=False, indent=1, allow_nan=False).encode()
        ),
    )


def read(path):
    return json.loads(path.read_text())


class Faces(Dataset):
    def __init__(self, records, root, *, geometry=None, boxes=None, anonymous=False):
        self.records = records
        self.root = Path(root)
        self.geometry = geometry
        self.boxes = boxes
        self.anonymous = anonymous

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        rel = Path(self.records[index].path)
        path = self.root / (rel.with_suffix(".png") if self.anonymous else rel)
        try:
            with Image.open(path) as img:
                rgb = np.array(img.convert("RGB"))
            if self.geometry is None:
                return rgb, (0, 0, rgb.shape[1], rgb.shape[0])
            if self.anonymous:
                if rgb.shape != (256, 256, 3):
                    raise ValueError("PNG canvas differs from locked geometry")
                return rgb, self.boxes[index]
            g = load_geometry(self.geometry / rel.with_suffix(".npz"))
            if tuple(g.canvas_size) != (256, 256):
                raise ValueError("Wrong geometry canvas")
            return source_image_to_canvas(rgb, g), clip_box(
                source_to_canvas_box(g.face_box, g), (256, 256)
            )
        except Exception as exc:
            raise RuntimeError(f"Failed to read locked sample {path}: {exc}") from exc


def protocol(cfg):
    data = load_runtime_config("configs/data.yaml", "data")
    fer = data["fer2013"]
    fer_records = read_manifest(fer["manifest"], "test")
    if tuple(fer["classes"]) != CLASSES or any(
        CLASSES[r.label] != r.class_name for r in fer_records
    ):
        raise ValueError("FER truth order differs")
    configs = [load_runtime_config(p, "joint_eval") for p in cfg["joint_configs"]]
    first = configs[0]
    for c in configs:
        if (
            c["data"] != first["data"]
            or c["data"]["split"] != "val"
            or c["data"]["canvas_size"] != [256, 256]
            or c["models"]["identity"] != first["models"]["identity"]
            or c["privacy"] != first["privacy"]
            or c["utility"] != first["utility"]
        ):
            raise ValueError("Inconsistent Val joint protocol")
    d = first["data"]
    geometry = Path(d["geometry_root"])
    all_val = read_manifest(d["manifest"], "val")
    valid, missing = [], []
    for rec in all_val:
        if (geometry / Path(rec.path).with_suffix(".npz")).is_file():
            valid.append(rec)
        else:
            missing.append(rec.path)
    for group in (valid, fer_records):
        if not group or len({r.path for r in group}) != len(group):
            raise ValueError("Empty or duplicated sample set")
    return (
        Faces(fer_records, fer["root"]),
        Faces(valid, d["original_root"], geometry=geometry),
        configs,
        missing,
    )


def inventory(cfg, fer, pins, configs, missing):
    paths = {CONFIG, Path("configs/data.yaml"), *map(Path, cfg["joint_configs"])}
    paths.update(Path(__file__).resolve().parent.glob("*.py"))
    paths.update(Path("src/facial_recog").rglob("*.py"))
    for spec in cfg["evaluators"].values():
        paths.add(Path(spec["checkpoint"]))
        if "ir50" in spec:
            paths.update(Path(spec[k]) for k in ("ir50", "landmarks"))
        if "config" in spec:
            paths.add(Path(spec["config"]))
    data = load_runtime_config("configs/data.yaml", "data")
    paths.update(Path(data[k]["manifest"]) for k in ("pins", "fer2013"))
    paths.update(fer.root / r.path for r in fer.records)
    paths.update(pins.root / r.path for r in pins.records)
    paths.update(pins.geometry / Path(r.path).with_suffix(".npz") for r in pins.records)
    paths.update(DUAL.glob("*.npz"))
    au_root = Path("outputs/reports/val/cgan_paired")
    paths.update(au_root / name for name in ("paired_predictions.npz", "pins_au_comparison.json"))
    for name in ("scratch_r18_cbam_regularized_v2", "pretrained_r34_imagenet_v1"):
        paths.add(Path(f"outputs/reports/fer/{name}_test.json"))
    for p in ("emotiefflib", "feat", "poster_v2"):
        if p == "poster_v2" and "poster" not in cfg["evaluators"]:
            continue
        if p == "feat" and "pyfeat" not in cfg["evaluators"]:
            continue
        if p == "emotiefflib" and "emotieff" not in cfg["evaluators"]:
            continue
        import importlib

        paths.update(Path(importlib.import_module(p).__file__).parent.rglob("*.py"))
    runs = {}
    for c in configs:
        for spec in c["models"].values():
            paths.update(Path(spec[k]) for k in ("checkpoint", "config"))
        report = Path(c["output"]["report"])
        paths.add(report)
        history = read(report)
        if (
            history["split"] != "val"
            or history["samples"] != len(pins)
            or history["identity_checkpoint_epoch"] != 69
        ):
            raise ValueError(f"Historical cohort mismatch: {report}")
        root = Path(c["anonymized"]["root"])
        for name in c["anonymized"]["runs"]:
            folder = root / name
            manifest = _validate_run(
                folder, pins.records, require_exact_subset=True, canvas_size=(256, 256)
            )
            items = [i for i in manifest["items"] if i["status"] == "ok"]
            if len(items) != len(pins) or any(
                i["output"] != str(Path(i["input"]).with_suffix(".png")) for i in items
            ):
                raise ValueError(f"Invalid image mapping in {folder}")
            paths.add(folder / "manifest.json")
            paths.update(folder / i["output"] for i in items)
            if manifest.get("checkpoint"):
                checkpoint = Path(manifest["checkpoint"])
                if checkpoint.is_dir():
                    files = [p for p in checkpoint.rglob("*") if p.is_file()]
                    if not files:
                        raise ValueError(f"Empty checkpoint at {checkpoint}")
                    paths.update(files)
                else:
                    paths.add(checkpoint)
            (row,) = [r for r in history["runs"] if r["run"] == name]
            key = root.name + "__" + name
            entry = dict(
                folder=str(folder),
                method=root.name,
                strength=row["strength"],
                privacy=row["privacy"],
                historical_ecr=row["utility"]["ecr"],
                historical_macro=row["utility"]["macro_ecr"],
            )
            if runs.setdefault(key, entry) != entry:
                raise ValueError(f"Overlapping historical reports differ: {key}")
    return dict(
        runs=runs,
        files={str(p): digest(p) for p in sorted(paths)},
        missing_geometry=missing,
        classes=CLASSES,
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        versions=dict(
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(),
            packages={
                p: version(p)
                for p in ("timm", "numpy", "torchvision", "safetensors", "pillow", "matplotlib")
            },
        ),
    )


def smoke(models, pins, cfg):
    batch_size = max(s["batch_size"] for s in cfg["evaluators"].values())
    if len(pins) < batch_size:
        raise ValueError("Insufficient images for configured batch")
    samples = [pins[i] for i in range(batch_size)]
    rows = {}
    for name, model in models.items():
        batch_size = cfg["evaluators"][name]["batch_size"]
        batch = samples[:batch_size]
        internal = name in ("scratch", "pretrained")
        torch.backends.cudnn.allow_tf32 = internal
        p = model.predict(batch)
        one = model.predict(batch[:1])
        drift = {field: float(np.abs(p[field][:1] - one[field]).max()) for field in p}
        np.testing.assert_array_equal(p["fer"][:1].argmax(1), one["fer"].argmax(1))
        for field in p:
            np.testing.assert_allclose(
                p[field][:1], one[field], atol=1e-3 if internal else 1e-4, rtol=0
            )
        # Independent semantic lookup in official output order.
        if isinstance(model, EmotiEff):
            _, raw = model.engine.predict_emotions(crops(batch), logits=False)
            np.testing.assert_allclose(raw, p["fer"], atol=2e-6)
        if isinstance(model, Poster):
            from torchvision import transforms as T

            # The official main.py ImageFolder test transform and forward.
            transform = T.Compose(
                [
                    T.Resize((224, 224)),
                    T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            )
            tensor = torch.stack([transform(Image.fromarray(x)) for x in crops(batch)])
            with torch.inference_mode():
                raw = model.model(tensor.to(model.device)).softmax(1).cpu().numpy()
            np.testing.assert_allclose(raw[:, [6, 5, 4, 1, 0, 2, 3]], p["fer"], atol=2e-6)
        if isinstance(model, PyFeat):
            out = model.engine(model.chips(batch))
            np.testing.assert_allclose(out.emotion[:, [6, 5, 4, 1, 0, 2, 3]], p["fer"], atol=2e-6)
            np.testing.assert_allclose(out.au, p["au"], atol=2e-6)
            np.testing.assert_allclose(
                np.column_stack((out.valence, out.arousal)), p["va"], atol=2e-6
            )
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for _ in range(3):
            again = model.predict(batch)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        for field in p:
            np.testing.assert_allclose(p[field], again[field], atol=2e-6, rtol=0)
        rows[name] = dict(
            batch=batch_size,
            single_batch_max_abs=drift,
            images_per_second=3 * batch_size / elapsed,
            peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
            peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        )
    return rows


def shard(key, dataset, models, cfg, lock, *, report_dir=None):
    path = (REPORT if report_dir is None else report_dir) / "predictions" / (key + ".npz")
    paths = np.array([r.path for r in dataset.records])
    if not path.exists():
        arrays = {}
        boxes = []
        sizes = {n: cfg["evaluators"][n]["batch_size"] for n in models}
        loader = DataLoader(
            dataset,
            batch_size=max(sizes.values()),
            num_workers=cfg["workers"],
            shuffle=False,
            collate_fn=list,
        )
        for batch in loader:
            boxes.extend(box for _, box in batch)
            for name, model in models.items():
                torch.backends.cudnn.allow_tf32 = name in ("scratch", "pretrained")
                for start in range(0, len(batch), sizes[name]):
                    for field, val in model.predict(batch[start : start + sizes[name]]).items():
                        arrays.setdefault(name + "_" + field, []).append(val)
        values = {name: np.concatenate(v) for name, v in arrays.items()}
        atomic(
            path,
            lambda f: np.savez_compressed(
                f,
                paths=paths,
                labels=[r.label for r in dataset.records],
                lock=lock,
                boxes=boxes,
                **values,
            ),
        )
    with np.load(path) as result:
        if (
            str(result["lock"]) != lock
            or not np.array_equal(paths, result["paths"])
            or not np.array_equal(result["labels"], [r.label for r in dataset.records])
        ):
            raise ValueError(f"Stale shard at {path}")
        print("verified", key, len(paths), flush=True)
        return {k: result[k] for k in result.files}


def phase_one(models, cfg, fer, pins, lock):
    from report import original_report

    f = shard("fer_test", fer, models, cfg, lock)
    scores = {n: classification_report(f["labels"], f[n + "_fer"].argmax(1), 7) for n in models}
    p = shard("pins_val", pins, models, cfg, lock)
    for name in ("scratch", "pretrained"):
        if name in models:
            with np.load(DUAL / f"v6_best_{name}.npz") as old:
                np.testing.assert_array_equal(old["paths"], p["paths"])
                np.testing.assert_array_equal(old["labels"], p["labels"])
                np.testing.assert_array_equal(
                    old["original_probabilities"].argmax(1), p[name + "_fer"].argmax(1)
                )
    for name, ckpt in (
        ("scratch", "scratch_r18_cbam_regularized_v2"),
        ("pretrained", "pretrained_r34_imagenet_v1"),
    ):
        if name in models:
            historical = read(Path(f"outputs/reports/fer/{ckpt}_test.json"))
            np.testing.assert_array_equal(
                historical["confusion_matrix"], scores[name]["confusion_matrix"]
            )
    return dict(lock=lock, fer=scores, pins=original_report(p, list(models), REPORT))


def main():
    global REPORT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["freeze", "smoke", "validate", "val", "report"])
    parser.add_argument("--report-dir", type=Path, default=REPORT)
    args = parser.parse_args()
    REPORT = args.report_dir
    if not REPORT.resolve().is_relative_to(Path("outputs/reports/val").resolve()):
        raise ValueError("Choose a dedicated report directory under outputs/reports/val")
    cfg = load_runtime_config(CONFIG, "external_eval")
    REPORT.mkdir(parents=True, exist_ok=True)
    guard = (REPORT / ".lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.set_num_threads(1)
    cv2.setNumThreads(0)
    fer, pins, configs, missing = protocol(cfg)
    frozen = REPORT / "assets.json"
    if args.step == "freeze":
        if any(p.name != ".lock" for p in REPORT.iterdir()):
            raise FileExistsError("Freeze requires an empty dedicated report directory")
        save(frozen, inventory(cfg, fer, pins, configs, missing))
        return
    assets, lock = read(frozen), digest(frozen)
    for p, expected in assets["files"].items():
        if digest(p) != expected:
            raise ValueError(f"Frozen asset changed: {p}")
    if args.step == "report":
        from report import final_report

        final_report(assets, cfg, REPORT, lock)
        return
    models = {n: build_evaluator(n, s) for n, s in cfg["evaluators"].items()}
    if args.step == "smoke":
        save(REPORT / "smoke.json", dict(lock=lock, results=smoke(models, pins, cfg)))
        return
    if read(REPORT / "smoke.json")["lock"] != lock:
        raise ValueError("Smoke validation required")
    if args.step == "validate":
        save(REPORT / "phase_one.json", phase_one(models, cfg, fer, pins, lock))
        return
    if read(REPORT / "phase_one.json")["lock"] != lock:
        raise ValueError("Original validation required")
    orig = shard("pins_val", pins, models, cfg, lock)
    for key, run in assets["runs"].items():
        ds = Faces(
            pins.records, run["folder"], geometry=pins.geometry, boxes=orig["boxes"], anonymous=True
        )
        result = shard(key, ds, models, cfg, lock)
        if "scratch" in models:
            labels = orig["scratch_fer"].argmax(1)
            ecr = (result["scratch_fer"].argmax(1) == labels).mean()
            if abs(ecr - run["historical_ecr"]) > 1e-12:
                raise ValueError(f"Scratch ECR differs from frozen history at {key}: {ecr}")


if __name__ == "__main__":
    main()
