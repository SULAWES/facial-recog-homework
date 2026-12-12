"""Build reviewed FFHQ bank and freeze source-only assignments before diffusion."""

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from facial_recog.cli.eval_joint import _eligible_records
from facial_recog.cli.generate_geoanon import (
    asset_version,
    digest,
    load_bank,
    sample_inputs,
    save_json,
)
from facial_recog.core.config import load_runtime_config
from facial_recog.datasets.manifest import selected_indices
from facial_recog.datasets.transforms import align_five_points
from facial_recog.models.anonymizer.compatibility import (
    MAX_ID_COSINE,
    SHORTLIST,
    choose,
    neutral_shape,
    rank_candidates,
)
from facial_recog.models.anonymizer.geoanon import FaceGeometryEncoder, ProxyEncoder
from facial_recog.models.anonymizer.geoanon_geometry import warp
from facial_recog.preprocessing.face_geometry import (
    FACE_OVAL,
    MediaPipeFaceLandmarker,
    geometry_from_landmarks,
)

CONFIG = Path("configs/anonymizer/geoanon_v2.yaml")
REPORT = Path("outputs/reports/val/geoanon_v2")
REVIEW = Path("scripts/geoanon/reviewed_seeds.json")
SELECTION = Path("outputs/reports/val/geoanon_v1/selections/selection50.json")
AUXILIARY = {
    "buffalo_s.onnx": "9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f",
    "genderage.onnx": "4fde69b1c810857b88c64a335084f1c3fe8f01246c9a191b48c7bb756d6652fb",
}


def read(path):
    return json.loads(path.read_text())


def load_models(root):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    models = []
    for name, sha in AUXILIARY.items():
        path = root / "selector" / name
        if digest(path) != sha:
            raise ValueError(f"Auxiliary checkpoint mismatch: {name}")
        models.append(ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"]))
    return models


def predict(model, rgb):
    batch = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)
    return model.run(None, {model.get_inputs()[0].name: batch})[0][0]


def describe(models, rgb, geo):
    identity_model, attributes = models
    aligned = align_five_points(rgb, geo.five_points, 112)
    vector = predict(identity_model, (aligned.astype(np.float32) - 127.5) / 127.5)
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm < 1e-6:
        raise ValueError("Invalid independent identity feature")
    xy = geo.landmarks[:, :2]
    oval = xy[list(FACE_OVAL)]
    center = (oval.min(0) + oval.max(0)) / 2
    scale = 96 / (1.5 * np.ptp(oval, axis=0).max())
    matrix = np.column_stack([scale * np.eye(2), 48 - scale * center])
    # genderage.onnx includes its own subtraction and scaling.
    pred = predict(attributes, warp(rgb, matrix, 96))
    if not np.isfinite(pred).all():
        raise ValueError("Invalid appearance prediction")
    # Measure relative darkening from cheek to jaw on each side of the same face.
    radius = max(1, round(float(np.linalg.norm(geo.five_points[1] - geo.five_points[0])) * 0.06))

    def brightness(location):
        x, y = np.rint(location).astype(int)
        x = int(np.clip(x, 0, rgb.shape[1] - 1))
        y = int(np.clip(y, 0, rgb.shape[0] - 1))
        patch = rgb[max(0, y - radius) : y + radius + 1, max(0, x - radius) : x + radius + 1]
        return float(np.median(patch @ [0.299, 0.587, 0.114]))

    cheek = np.array([brightness(xy[i]) for i in (205, 425)])
    jaw = np.array([brightness(0.7 * xy[i] + 0.3 * xy[j]) for i, j in ((150, 61), (379, 291))])
    shadow = np.median((cheek - jaw) / np.maximum(cheek, 1))
    appearance = dict(
        style=int(pred[:2].argmax()),
        age_band=int(np.digitize(pred[2], [0.35, 0.50])),
        jaw_shadow=float(np.clip(2 * shadow, 0, 1)),
        cheek_light=float(cheek.mean() / 255),
    )
    return vector / norm, appearance


def make_bfm(root):
    sys.path.insert(0, str(root / "Face-Adapter"))
    from third_party.d3dfr.bfm import BFM

    return BFM(
        focal=1015 * 256 / 224,
        image_size=256,
        bfm_model_path=root / "adapter/third_party/BFM_model_front.mat",
    ).eval()


def shape_descriptor(bfm, shape):
    points = bfm.compute_shape(torch.as_tensor(shape), torch.zeros((1, 64)))
    return neutral_shape(points[0, bfm.keypoints].numpy())


def build(config, models, version):
    bank = Path(config["proxy_bank"])
    if bank.exists():
        raise FileExistsError(bank)
    bank.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=bank.parent) as temp:
        staging = Path(temp) / "proxies"
        encode_bank({**config, "proxy_bank": str(staging)}, models, version)
        staging.rename(bank)


def encode_bank(config, models, version):
    bank = Path(config["proxy_bank"])
    review = read(REVIEW)
    seeds = [seed for entry in review for seed in entry["seeds"]]
    if len(seeds) != config["proxy_count"] or len(set(seeds)) != len(seeds):
        raise ValueError("Expected unique reviewed seeds for the whole proxy bank")
    encoder = ProxyEncoder(config["asset_root"])
    det = load_runtime_config("configs/preprocess/face_geometry.yaml", "face_geometry")
    items = []
    bank.mkdir(parents=True, exist_ok=False)
    with MediaPipeFaceLandmarker(det["model_asset"]) as detector:
        for entry in review:
            pool = REPORT / entry["pool"]
            screen = read(pool / "screen.json")
            if screen["assets"] != version:
                raise ValueError("Screening used different weights")
            candidates = {i["seed"]: i for i in screen["items"] if i["accepted"]}
            for seed in entry["seeds"]:
                src = pool / f"{seed}.png"
                name = f"proxy_{len(items):03d}"
                target = bank / f"{name}.png"
                shutil.copyfile(src, target)
                if digest(target) != candidates[seed]["image_sha256"]:
                    raise ValueError(f"Screened image changed: {seed}")
                with Image.open(target) as im:
                    rgb = np.array(im.convert("RGB"))
                lm = detector.detect(rgb)
                if lm is None:
                    raise ValueError(f"Lost proxy detection for seed {seed}")
                g = geometry_from_landmarks(lm, rgb.shape[1::-1])
                aux, attributes = describe(models, rgb, g)
                cond = bank / f"{name}.npz"
                np.savez_compressed(
                    cond, image_sha256=digest(target), aux=aux, **encoder.encode(rgb, g)
                )
                items.append(
                    dict(
                        proxy=name,
                        seed=seed,
                        image_sha256=digest(target),
                        condition_sha256=digest(cond),
                        appearance=attributes,
                        lip_gap=candidates[seed]["lip_gap"],
                        corner_lift=candidates[seed]["corner_lift"],
                    )
                )
    save_json(
        bank / "manifest.json",
        dict(items=items, assets=version, review_sha256=digest(REVIEW), auxiliary=AUXILIARY),
    )
    load_bank(config, version)


def plan(config, models, version, selection, output):
    if output.exists():
        raise FileExistsError(output)
    root = Path(config["asset_root"])
    bank = Path(config["proxy_bank"])
    manifest = read(bank / "manifest.json")
    if manifest["review_sha256"] != digest(REVIEW) or manifest["auxiliary"] != AUXILIARY:
        raise ValueError("Proxy review or auxiliary model changed")
    bfm = make_bfm(root)
    proxies = []
    for meta, cond in load_bank(config, version):
        with np.load(bank / (meta["proxy"] + ".npz"), allow_pickle=False) as f:
            proxies.append(
                dict(**meta, identity=f["aux"], shape=shape_descriptor(bfm, cond["shape"]))
            )
    data = load_runtime_config("configs/data.yaml", "data")["pins"]
    geom = Path("data/processed/pins/geometry")
    full, _ = _eligible_records(Path(data["manifest"]), geom, "val", "skip", None)
    indices = selected_indices(selection, full) if selection else range(len(full))
    encoder = FaceGeometryEncoder(root)
    rows = []
    for i in indices:
        rel = Path(full[i].path)
        g, rgb, _, signature = sample_inputs(data, geom, rel)
        signature += version["lock"] + version["face_adapter"] + "/target_v1"
        crop, align, _, _, coeff = encoder.fit(rgb, g)
        with np.load(Path(config["geometry_cache"]) / rel.with_suffix(".npz")) as f:
            if str(f["signature"]) != signature:
                raise ValueError(f"Stale geometry: {rel}")
            np.testing.assert_array_equal(f["crop"], crop)
            np.testing.assert_array_equal(f["align"], align)
        aux, appearance = describe(models, rgb, g)
        shape = shape_descriptor(bfm, coeff[:, :80].cpu().numpy())
        ranked = rank_candidates(dict(identity=aux, appearance=appearance, shape=shape), proxies)
        seed = config["seed"] + i
        rows.append(
            dict(
                input=str(rel),
                full_index=i,
                source_geometry_digest=signature,
                appearance=appearance,
                candidates=ranked,
                selected=choose(ranked, seed),
                random_proxy=proxies[int(np.random.default_rng(seed).integers(len(proxies)))][
                    "proxy"
                ],
            )
        )
    save_json(
        output,
        dict(
            items=rows,
            max_id_cosine=MAX_ID_COSINE,
            shortlist_size=SHORTLIST,
            bank_sha256=digest(bank / "manifest.json"),
            config_sha256=digest(CONFIG),
            selection_sha256=digest(selection) if selection else None,
            assets=version,
            input_manifest_sha256=digest(data["manifest"]),
            auxiliary=AUXILIARY,
        ),
    )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["bank", "plan"])
    p.add_argument("--selection", type=Path, default=SELECTION)
    p.add_argument("--output", type=Path, default=REPORT / "plan50.json")
    args = p.parse_args()
    config = load_runtime_config(CONFIG, "geoanon")
    version = asset_version(config)
    models = load_models(Path(config["asset_root"]))
    if args.stage == "bank":
        build(config, models, version)
    else:
        plan(config, models, version, args.selection, args.output)


if __name__ == "__main__":
    main()
