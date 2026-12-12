"""Replay the three rows in the published contact sheet, with six null-mode calls."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from PIL import Image

from facial_recog.cli.generate_geoanon import (
    asset_version,
    digest,
    load_bank,
    sample_inputs,
    save_json,
)
from facial_recog.core.config import load_runtime_config
from facial_recog.models.anonymizer.geoanon import FaceGeometryEncoder, GeoAnon

REPORT = Path("outputs/reports/val/geoanon_v1")
DIAGNOSTIC = REPORT / "expression_diagnostic"
CONFIG = Path("configs/anonymizer/geoanon_v1.yaml")
CLEAN = "proxy_027"
ROWS = (1, 6, 8)
SHEET_SHA = "b65f2f9835373db6055d4b4bd67eb654f67e20c446a7d4a5ee57cd41bcd8afbe"


def projected(backend, coeff, align):
    xy = backend.bfm.get_lm68(coeff)[0].cpu().numpy()
    return cv2.transform(xy[None], cv2.invertAffineTransform(align))[0]


def png(directory, name, array):
    Image.fromarray(array).save(directory / (name + ".png"))


def capture(backend, rgb, canvas, geometry, cache, proxy, seed):
    # Observe the actual pipeline input and output while running the production compositor.
    stages = {}
    pipe = backend.pipe

    def observe(**kwargs):
        if stages:
            raise RuntimeError("Unexpected second diffusion call")
        control = kwargs["image"][0].float().permute(1, 2, 0)
        stages["control"] = ((control + 1) * 127.5).round().byte().cpu().numpy()
        result = pipe(**kwargs)
        stages["raw512"] = np.asarray(result.images[0])
        return result

    with patch.object(backend, "pipe", observe):
        final, control, alpha = backend.render(rgb, canvas, geometry, cache, proxy, "null", seed)
    np.testing.assert_array_equal(stages["control"], control)
    return final, control, alpha, stages["raw512"]


@torch.inference_mode()
def run(output):
    config = load_runtime_config(CONFIG, "geoanon")
    history = REPORT / "paired/inputs/geoanon_null"
    previous = json.loads((history / "manifest.json").read_text())
    selection = REPORT / "selections/selection10.json"
    rows = json.loads(selection.read_text())["items"]
    by_path = {r["input"]: r for r in previous["items"]}
    version = asset_version(config)
    bank = {meta["proxy"]: (meta, arrays) for meta, arrays in load_bank(config, version)}
    data = load_runtime_config("configs/data.yaml", "data")["pins"]
    bank_path = Path(config["proxy_bank"])
    if not (
        previous["assets"] == version
        and previous["config_sha256"] == digest(CONFIG)
        and previous["bank_sha256"] == digest(bank_path / "manifest.json")
        and previous["input_manifest_sha256"] == digest(data["manifest"])
        and digest(REPORT / "paired/comparison.jpg") == SHEET_SHA
        and previous["appearance_mode"] == "null"
    ):
        raise ValueError("Published experiment inputs changed")
    backend = GeoAnon(config)
    encoder = FaceGeometryEncoder(config["asset_root"])
    output.mkdir(parents=True, exist_ok=False)
    log = dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        config_sha256=digest(CONFIG),
        bank_sha256=previous["bank_sha256"],
        sheet_sha256=SHEET_SHA,
        selection_sha256=digest(selection),
        mode="null",
        clean=CLEAN,
        assets=version,
        config=config,
        calls=0,
        items=[],
    )
    for row in ROWS:
        record = rows[row - 1]
        item = by_path[record["input"]]
        rel = Path(item["input"])
        seed = item["seed"]
        if (
            item["status"] != "ok"
            or item["full_index"] != record["full_index"]
            or seed != config["seed"] + item["full_index"]
            or item["proxy"] == CLEAN
        ):
            raise ValueError(f"Inconsistent historical row {row}")
        folder = output / f"row{row}"
        folder.mkdir()
        geo, rgb, canvas, signature = sample_inputs(data, Path("data/processed/pins/geometry"), rel)
        cache_file = Path(config["geometry_cache"]) / rel.with_suffix(".npz")
        with np.load(cache_file, allow_pickle=False) as f:
            cache = dict(f)
        if str(cache["signature"]) != item["source_geometry_digest"] or (
            signature + version["lock"] + version["face_adapter"] + "/target_v1"
        ) != str(cache["signature"]):
            raise ValueError("Wrong target cache")
        crop, align, crop_rgb, _, own = encoder.fit(rgb, geo)
        for key, matrix in [("crop", crop), ("align", align)]:
            np.testing.assert_array_equal(cache[key], matrix)
        for part in (slice(80, 144), slice(224, 227), slice(254, 261)):
            np.testing.assert_array_equal(own.cpu().numpy()[:, part], cache["coeff"][:, part])
        self_xy = projected(backend, own, align)
        png(folder, "source512", crop_rgb)
        png(folder, "source256", canvas)
        np.save(folder / "self_bfm68.npy", self_xy)
        for arm, name in (("assigned", item["proxy"]), ("clean", CLEAN)):
            meta, proxy = bank[name]
            dest = folder / arm
            dest.mkdir()
            coeff = torch.from_numpy(cache["coeff"].copy()).cuda()
            coeff[:, :80] = torch.from_numpy(proxy["shape"]).cuda()
            np.save(dest / "mixed_bfm68.npy", projected(backend, coeff, align))
            result = dict(
                row=row,
                input=str(rel),
                full_index=item["full_index"],
                arm=arm,
                proxy=name,
                proxy_seed=meta["seed"],
                seed=seed,
                status="started",
            )
            log["items"].append(result)
            log["calls"] += 1
            save_json(output / "replay.json", log)
            final, control, alpha, raw = capture(backend, rgb, canvas, geo, cache, proxy, seed)
            for tag, array in (("raw512", raw), ("control512", control), ("final256", final)):
                png(dest, tag, array)
            np.save(dest / "alpha512.npy", alpha)
            result.update(
                status="ok",
                control_sha256=hashlib.sha256(control.tobytes()).hexdigest(),
                final_sha256=digest(dest / "final256.png"),
            )
            if arm == "assigned":
                historical_png = history / item["output"]
                if digest(historical_png) != item["png_sha256"]:
                    raise ValueError("Published PNG changed")
                result["same_control"] = result["control_sha256"] == item["control_sha256"]
                with Image.open(historical_png) as im:
                    delta = np.abs(np.asarray(im).astype(int) - final)
                result.update(
                    same_pixels=not bool(delta.any()),
                    max_abs=int(delta.max()),
                    pixel_mae=float(delta.mean()),
                )
            save_json(output / "replay.json", log)
    if not all(r["same_control"] for r in log["items"] if r["arm"] == "assigned"):
        raise RuntimeError("Historical control mismatch; inspect replay.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DIAGNOSTIC)
    torch.set_num_threads(4)
    run(parser.parse_args().output)
