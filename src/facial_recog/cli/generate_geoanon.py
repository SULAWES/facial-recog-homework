"""Build synthetic proxies, cache native target geometry, and render GeoAnon PNGs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from facial_recog.cli.eval_joint import _eligible_records
from facial_recog.core.config import load_runtime_config
from facial_recog.core.registry import ANONYMIZERS
from facial_recog.datasets.generation_manifest import successful_paths
from facial_recog.datasets.manifest import selected_indices
from facial_recog.models.anonymizer.compatibility import validate_plan
from facial_recog.models.anonymizer.geoanon import (
    FaceGeometryEncoder,
    ProxyEncoder,
    frozen,
    prepare_target,
)
from facial_recog.preprocessing.face_geometry import (
    MediaPipeFaceLandmarker,
    geometry_from_landmarks,
    load_geometry,
    source_image_to_canvas,
)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def asset_version(config, *, geometry_only=False):
    assets = Path(config["asset_root"])
    if geometry_only:
        lock = Path("scripts/geoanon/assets.json")
        spec = json.loads(lock.read_text())["adapter"]
        for name in ("79999_iter.pth", "d3dfr_res50_nofc.pth", "resnet18-5c106cde.pth"):
            rel = "third_party/" + name
            if digest(assets / "adapter" / rel) != spec["files"][rel]:
                raise ValueError(f"Frozen geometry weight differs: {name}")
        head = subprocess.check_output(
            ["git", "-C", assets / "Face-Adapter", "rev-parse", "HEAD"], text=True
        ).strip()
        return dict(lock=digest(lock), face_adapter=head, adapter=spec["revision"])
    version = json.loads((assets / "verified.json").read_text())
    if version["lock"] != digest("scripts/geoanon/assets.json"):
        raise ValueError("GeoAnon asset lock differs; run prepare_assets")
    return version


@torch.inference_mode()
def build_bank(config):
    assets, bank = Path(config["asset_root"]), Path(config["proxy_bank"])
    version = asset_version(config)
    if bank.exists():
        raise FileExistsError(bank)
    sys.path.insert(0, str(assets / "stylegan2-ada-pytorch"))
    import legacy

    with (assets / "ffhq.pkl").open("rb") as f:
        generator = frozen(legacy.load_network_pkl(f)["G_ema"])
    encoder = ProxyEncoder(assets)
    detector_config = load_runtime_config("configs/preprocess/face_geometry.yaml", "face_geometry")
    items, rejected = [], []
    bank.mkdir(parents=True)
    with MediaPipeFaceLandmarker(detector_config["model_asset"]) as detector:
        for seed in range(config["seed"], config["seed"] + config["proxy_count"] * 8):
            z = torch.from_numpy(np.random.RandomState(seed).randn(1, generator.z_dim)).cuda()
            pixels = generator(z, None, truncation_psi=0.7, noise_mode="const", force_fp32=True)[
                0
            ].permute(1, 2, 0)
            rgb = (pixels * 127.5 + 128).clamp(0, 255).byte().cpu().numpy()
            lm = detector.detect(rgb)
            reason = None
            if lm is None:
                reason = "no_face"
            else:
                geometry = geometry_from_landmarks(lm, (rgb.shape[1], rgb.shape[0]))
                eyes = geometry.five_points[:2]
                if (
                    np.linalg.norm(eyes[1] - eyes[0]) < 0.16 * rgb.shape[1]
                    or abs(eyes[1, 1] - eyes[0, 1]) > 0.10 * rgb.shape[0]
                ):
                    reason = "small_or_tilted_face"
            if reason:
                rejected.append(dict(seed=seed, reason=reason))
                continue
            pack = encoder.encode(rgb, geometry)
            if not all(np.isfinite(a).all() for a in pack.values()):
                rejected.append(dict(seed=seed, reason="nonfinite_tokens"))
                continue
            name = f"proxy_{len(items):03d}"
            image, cond = bank / f"{name}.png", bank / f"{name}.npz"
            Image.fromarray(rgb).save(image)
            np.savez_compressed(cond, image_sha256=digest(image), **pack)
            items.append(
                dict(
                    proxy=name, seed=seed, image_sha256=digest(image), condition_sha256=digest(cond)
                )
            )
            print(name, seed, flush=True)
            if len(items) == config["proxy_count"]:
                break
    save_json(bank / "manifest.json", dict(assets=version, items=items, rejected=rejected))
    if len(items) != config["proxy_count"]:
        raise RuntimeError("Insufficient screened synthetic identities")


def load_bank(config, version):
    bank = Path(config["proxy_bank"])
    manifest = json.loads((bank / "manifest.json").read_text())
    if manifest["assets"] != version or len(manifest["items"]) != config["proxy_count"]:
        raise ValueError("Proxy bank size or asset version differs")
    result = []
    for index, item in enumerate(manifest["items"]):
        name = f"proxy_{index:03d}"
        path = bank / f"{name}.npz"
        if (
            name != item["proxy"]
            or digest(bank / f"{name}.png") != item["image_sha256"]
            or digest(path) != item["condition_sha256"]
        ):
            raise ValueError(f"Proxy bank checksum differs: {name}")
        with np.load(path, allow_pickle=False) as pack:
            if str(pack["image_sha256"]) != item["image_sha256"]:
                raise ValueError(f"Mismatched proxy image and conditions: {name}")
            arrays = {k: pack[k] for k in ("shape", "identity", "appearance")}
        for k, v in arrays.items():
            if v.shape != ((1, 80) if k == "shape" else (1, 77, 768)) or not np.isfinite(v).all():
                raise ValueError(f"Invalid proxy condition: {name}/{k}")
        result.append((item, arrays))
    return result


def select_samples(records, geometry_dir, output):
    # Rank images by absolute yaw proxy and mouth opening. Sample within geometry strata
    # before running generation or reading anonymized predictions.
    if output.exists():
        raise FileExistsError(output)
    metrics = []
    for i, record in enumerate(records):
        g = load_geometry(geometry_dir / Path(record.path).with_suffix(".npz"))
        eyes, nose = g.five_points[:2], g.five_points[2]
        span = max(np.linalg.norm(eyes[0] - eyes[1]), 1)
        yaw = abs((nose - eyes.mean(0)) @ (eyes[1] - eyes[0])) / span**2
        opening = np.linalg.norm(g.landmarks[13, :2] - g.landmarks[14, :2]) / span
        metrics.append((yaw, opening, i))
    groups = []
    for yaw_bin in np.array_split(sorted(metrics), 5):
        groups.extend(np.array_split(sorted(yaw_bin, key=lambda m: m[1]), 2))
    rng = np.random.default_rng(42)
    pilot, paired = [], []
    for group in groups:
        indices = rng.choice(group[:, 2].astype(int), 5, replace=False)
        pilot.append(int(indices[0]))
        paired.extend(map(int, indices))
    for size, selection in ((10, pilot), (50, paired)):
        save_json(
            output / f"selection{size}.json",
            dict(
                seed=42,
                split="val",
                items=[dict(full_index=i, input=records[i].path) for i in sorted(selection)],
            ),
        )


def sample_inputs(data, geom, rel):
    gpath = geom / rel.with_suffix(".npz")
    g = load_geometry(gpath)
    if tuple(g.canvas_size) != (256, 256):
        raise ValueError("Wrong geometry canvas")
    path = Path(data["root"]) / rel
    with Image.open(path) as im:
        rgb = np.array(im.convert("RGB"))
    canvas = source_image_to_canvas(rgb, g)
    return g, rgb, canvas, digest(path) + digest(gpath)


@torch.inference_mode()
def run(args, config):
    data = load_runtime_config("configs/data.yaml", "data")["pins"]
    geometry_dir = Path("data/processed/pins/geometry")
    records, missing = _eligible_records(Path(data["manifest"]), geometry_dir, "val", "skip", None)
    if args.action == "select":
        return select_samples(records, geometry_dir, args.output)
    indices = selected_indices(args.selection, records) if args.selection else range(len(records))
    inputs = [Path(records[i].path) for i in indices]
    if any(p.is_absolute() or ".." in p.parts or not p.name for p in inputs):
        raise ValueError("GeoAnon inputs must be relative paths inside the Pins directory")
    if len({p.with_suffix(".png") for p in inputs}) != len(indices):
        raise ValueError("Duplicate output path")
    version = asset_version(config, geometry_only=args.action == "cache")
    root = args.output if args.action == "cache" else args.output / ("geoanon_" + args.mode)
    root.mkdir(parents=True, exist_ok=False)
    cache_root = Path(config["geometry_cache"])
    items = []
    header = dict(
        schema_version=3,
        method="geoanon",
        action=args.action,
        strength=1.0,
        appearance_mode=args.mode,
        split="val",
        coordinate_space="geometry_canvas",
        canvas_size=[256, 256],
        diffusion_size=[512, 512],
        assets=version,
        seed=config["seed"],
        selected_count=len(indices),
        skipped_missing_geometry=missing,
        config_sha256=digest(args.config),
        input_manifest_sha256=digest(data["manifest"]),
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    )
    cache_version = version["lock"] + version["face_adapter"] + "/target_v1"
    header["backend_sha256"] = [
        digest(Path(__file__).parents[1] / "models/anonymizer" / name)
        for name in ("geoanon.py", "geoanon_geometry.py")
    ]
    reused = {}
    plan_path = getattr(args, "proxy_plan", None)
    planned = {}
    try:
        if args.action == "cache":
            encoder = FaceGeometryEncoder(config["asset_root"])
            from third_party.model_parsing import get_face_parsing

            parser = frozen(get_face_parsing(encoder.ckpt / "third_party/79999_iter.pth"))
        else:
            bank = load_bank(config, version)
            backend = ANONYMIZERS.build(config["backend"], config=config)
        if args.action == "generate":
            header["bank_sha256"] = digest(Path(config["proxy_bank"]) / "manifest.json")
            if plan_path:
                if args.mode != "null" or args.reuse:
                    raise ValueError("Compatibility plans require a fresh null-mode generation")
                content = plan_path.read_bytes()
                expected = [(i, records[i].path) for i in indices]
                planned = validate_plan(json.loads(content), expected, bank, header)
                header.update(
                    proxy_policy="compatible",
                    plan_sha256=hashlib.sha256(content).hexdigest(),
                )
                by_name = {meta["proxy"]: (meta, arrays) for meta, arrays in bank}
            if args.reuse:
                previous = json.loads((args.reuse / "manifest.json").read_text())
                successful_paths(previous, args.reuse)
                keys = (
                    "assets",
                    "config_sha256",
                    "bank_sha256",
                    "input_manifest_sha256",
                    "appearance_mode",
                    "backend_sha256",
                )
                if any(previous[k] != header[k] for k in keys):
                    raise ValueError("Earlier run uses different generation conditions")
                reused = {r["input"]: r for r in previous["items"]}
    except Exception as exc:
        failures = [
            dict(
                input=records[i].path,
                full_index=i,
                seed=config["seed"] + i,
                status="failed",
                reason=f"setup: {type(exc).__name__}: {exc}",
            )
            for i in indices
        ]
        save_json(
            root / "manifest.json",
            dict(
                **header, count=len(indices), failed=len(indices), failure_rate=1.0, items=failures
            ),
        )
        raise
    torch.cuda.reset_peak_memory_stats()
    for i in indices:
        rel = Path(records[i].path)
        seed = config["seed"] + i
        item = dict(input=rel.as_posix(), full_index=i, seed=seed)
        start = time.perf_counter()
        try:
            if args.action == "generate":
                if planned:
                    selected = planned[i]["selected"]
                    proxy, cond = by_name[selected["proxy"]]
                    item["selection"] = selected
                else:
                    proxy, cond = bank[np.random.default_rng(seed).integers(len(bank))]
                item.update(proxy=proxy["proxy"], proxy_seed=proxy["seed"])
            g, rgb, canvas, signature = sample_inputs(data, geometry_dir, rel)
            path = cache_root / rel.with_suffix(".npz")
            signature += cache_version
            if planned and planned[i]["source_geometry_digest"] != signature:
                raise ValueError("Selection used different source pixels or geometry")
            if args.action == "cache" and not path.exists():
                pack = prepare_target(encoder, parser, rgb, g)
                path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
                    np.savez_compressed(tmp, signature=signature, **pack)
                    tmp.flush()
                    try:
                        os.link(tmp.name, path)
                    except FileExistsError:
                        pass  # The winning writer's signature is checked below.
            with np.load(path, allow_pickle=False) as cache:
                if str(cache["signature"]) != signature:
                    raise ValueError("Stale target geometry cache")
                if args.action == "generate":
                    output = rel.with_suffix(".png")
                    (root / rel.parent).mkdir(parents=True, exist_ok=True)
                    item["source_geometry_digest"] = signature
                    old = reused.get(item["input"])
                    if old is not None:
                        if any(old[k] != item[k] for k in item):
                            raise ValueError(
                                "Previous PNG is not paired to the same source and proxy"
                            )
                        os.link(args.reuse / output, root / output)
                        item.update(old, reused_from=str(args.reuse))
                    else:
                        final, control, alpha = backend.render(
                            rgb, canvas, g, cache, cond, args.mode, seed
                        )
                        if np.array_equal(final, canvas):
                            raise ValueError("Identity replacement produced the original canvas")
                        Image.fromarray(final).save(root / output)
                        item.update(
                            output=output.as_posix(),
                            mask_source="geoanon_projected_union",
                            png_sha256=digest(root / output),
                            control_sha256=hashlib.sha256(control.tobytes()).hexdigest(),
                        )
                        if args.diagnostics:
                            panel = args.output / "review" / args.mode / rel.with_suffix(".jpg")
                            panel.parent.mkdir(parents=True, exist_ok=True)
                            sample = [
                                canvas,
                                control,
                                np.repeat(alpha[..., None] * 255, 3, axis=2),
                                final,
                            ]
                            Image.fromarray(
                                np.hstack(
                                    [
                                        cv2.resize(
                                            a, (256, 256), interpolation=cv2.INTER_AREA
                                        ).astype(np.uint8)
                                        for a in sample
                                    ]
                                )
                            ).save(panel, quality=92)
            item["status"] = "ok"
        except Exception as exc:
            item.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
            print(item["input"], item["reason"], flush=True)
        torch.cuda.synchronize()
        item.setdefault("latency_ms", (time.perf_counter() - start) * 1000)
        items.append(item)
        with (root / "attempts.jsonl").open("a") as f:
            f.write(json.dumps(item) + "\n")
    failed = sum(row["status"] != "ok" for row in items)
    save_json(
        root / "manifest.json",
        dict(
            **header,
            count=len(items),
            failed=failed,
            reused=sum("reused_from" in r for r in items),
            failure_rate=failed / len(items),
            mean_latency_ms=np.mean([r["latency_ms"] for r in items]),
            peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
            items=items,
        ),
    )
    if failed:
        raise RuntimeError(f"{failed}/{len(items)} attempts failed; see {root}/manifest.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/anonymizer/geoanon_v1.yaml"))
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("bank")
    for action in ("select", "cache", "generate"):
        command = sub.add_parser(action)
        command.add_argument("--output", type=Path, required=True)
        if action != "select":
            command.add_argument("--selection", type=Path)
        if action == "generate":
            command.add_argument("--proxy-plan", type=Path, help="Frozen compatibility choices")
            command.add_argument("--mode", choices=("null", "donor"), required=True)
            command.add_argument("--diagnostics", action="store_true")
            command.add_argument(
                "--reuse", type=Path, help="Verified previous run of the same mode"
            )
    args = parser.parse_args()
    config = load_runtime_config(args.config, "geoanon")
    torch.set_num_threads(4)
    if args.action == "bank":
        build_bank(config)
    else:
        args.mode = getattr(args, "mode", None)
        run(args, config)


if __name__ == "__main__":
    main()
