"""Single-image ablation of the Face-Adapter target appearance input on GeoAnon."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from diagnose_expression import CONFIG, DIAGNOSTIC, REPORT, capture, png, projected
from inspect_expression import load
from PIL import Image
from screen_appearance_proxies import OUTPUT

from facial_recog.cli.generate_geoanon import asset_version, digest, sample_inputs, save_json
from facial_recog.core.config import load_runtime_config
from facial_recog.models.anonymizer.geoanon import GeoAnon, ProxyEncoder
from facial_recog.models.anonymizer.geoanon_geometry import warp
from facial_recog.preprocessing.face_geometry import (
    MediaPipeFaceLandmarker,
    geometry_from_landmarks,
)

PROXY_SEED = 84
INPUT = "pins_Alexandra Daddario/Alexandra Daddario25_361.jpg"
ARMS = ("null", "official_target")


def read(path):
    return json.loads(path.read_text())


def fingerprint(value):
    if isinstance(value, torch.Generator):
        return dict(
            device=str(value.device),
            seed=value.initial_seed(),
            state=fingerprint(value.get_state()),
        )
    if isinstance(value, torch.Tensor):
        array = value.detach().contiguous().cpu().numpy()
        return dict(
            shape=list(array.shape),
            dtype=str(array.dtype),
            sha256=hashlib.sha256(array.tobytes()).hexdigest(),
        )
    return value


def check_pair(calls):
    if set(calls) != set(ARMS):
        raise ValueError("Missing paired calls")
    a, b = (calls[k] for k in ARMS)
    if a.keys() != b.keys() or {k for k in a if a[k] != b[k]} != {"controlnet_prompt_embeds"}:
        raise ValueError("Only the positive ControlNet appearance input may differ")


@torch.inference_mode()
def generate(output):
    config = load_runtime_config(CONFIG, "geoanon")
    version = asset_version(config)
    replay = read(DIAGNOSTIC / "replay.json")
    previous = read(REPORT / "paired/inputs/geoanon_null/manifest.json")
    record = next(i for i in previous["items"] if i["input"] == INPUT)
    if not (
        replay["config_sha256"] == digest(CONFIG) == previous["config_sha256"]
        and previous["assets"] == replay["assets"] == version
        and record["status"] == "ok"
        and record["seed"] == 117
        and record["full_index"] == 75
    ):
        raise ValueError("Row 1 generation provenance differs")
    pool = output / "candidates_74_138"
    screened = read(pool / "screen.json")
    candidate = next(i for i in screened["items"] if i["seed"] == PROXY_SEED)
    proxy_file = pool / f"{PROXY_SEED}.png"
    if not (
        candidate["accepted"]
        and screened["assets"] == version
        and candidate["image_sha256"] == digest(proxy_file)
    ):
        raise ValueError("Screened proxy provenance differs")
    data = load_runtime_config("configs/data.yaml", "data")["pins"]
    geo, rgb, canvas, signature = sample_inputs(
        data, Path("data/processed/pins/geometry"), Path(INPUT)
    )
    with np.load(Path(config["geometry_cache"]) / Path(INPUT).with_suffix(".npz")) as f:
        cache = dict(f)
    if not (
        str(cache["signature"])
        == record["source_geometry_digest"]
        == signature + version["lock"] + version["face_adapter"] + "/target_v1"
    ):
        raise ValueError("Source or cached coefficients changed")
    crop_rgb = warp(rgb, cache["crop"], 512)
    np.testing.assert_array_equal(crop_rgb, load(DIAGNOSTIC / "row1/source512.png"))
    np.testing.assert_array_equal(canvas, load(DIAGNOSTIC / "row1/source256.png"))
    dest = output / "pair"
    dest.mkdir(exist_ok=False)
    det = load_runtime_config("configs/preprocess/face_geometry.yaml", "face_geometry")
    proxy_rgb = load(proxy_file)
    with MediaPipeFaceLandmarker(det["model_asset"]) as detector:
        lm = detector.detect(proxy_rgb)
        if lm is None:
            raise ValueError("Selected proxy is no longer detectable")
        proxy_geo = geometry_from_landmarks(lm, proxy_rgb.shape[1::-1])
    enc = ProxyEncoder(config["asset_root"])
    proxy = enc.encode(proxy_rgb, proxy_geo)
    np.savez_compressed(dest / "proxy.npz", image_sha256=candidate["image_sha256"], **proxy)
    # Matches upstream infer.py's face-swapping (drive image) branch, on our fixed target crop.
    pixels = enc.processor(images=Image.fromarray(crop_rgb), return_tensors="pt").pixel_values
    target = enc.appearance(enc.vision(pixels.cuda()).last_hidden_state).to(torch.float16)
    del enc
    if target.shape != (1, 77, 768) or not target.isfinite().all():
        raise ValueError("Invalid official target tokens")
    backend = GeoAnon(config)
    coeff = torch.from_numpy(cache["coeff"].copy()).cuda()
    coeff[:, :80] = torch.from_numpy(proxy["shape"]).cuda()
    np.save(dest / "mixed68.npy", projected(backend, coeff, cache["align"]))
    calls = {}
    pipe = backend.pipe
    log = dict(
        input=INPUT,
        seed=record["seed"],
        proxy_seed=PROXY_SEED,
        proxy=candidate,
        target_crop=hashlib.sha256(crop_rgb.tobytes()).hexdigest(),
        config_sha256=digest(CONFIG),
        assets=version,
        config=config,
        source_geometry_digest=str(cache["signature"]),
        generation_script=digest(__file__),
        proxy_npz=digest(dest / "proxy.npz"),
        calls=calls,
        items={},
    )
    for arm in ARMS:
        folder = dest / arm
        folder.mkdir()

        def invoke(_arm=arm, **kwargs):
            if _arm in calls:
                raise RuntimeError("Unexpected second diffusion call")
            if not torch.equal(kwargs["controlnet_prompt_embeds"], backend.empty):
                raise ValueError("Expected original null path")
            if _arm == "official_target":
                kwargs["controlnet_prompt_embeds"] = target
            calls[_arm] = {key: fingerprint(v) for key, v in kwargs.items()}
            if len(calls) == 2:
                check_pair(calls)
            return pipe(**kwargs)

        log["items"][arm] = {"status": "started"}
        save_json(dest / "generation.json", log)
        try:
            with patch.object(backend, "pipe", invoke):
                final, control, alpha, raw = capture(
                    backend, rgb, canvas, geo, cache, proxy, record["seed"]
                )
            for tag, arr in (("raw512", raw), ("final256", final), ("control512", control)):
                png(folder, tag, arr)
            np.save(folder / "alpha.npy", alpha)
            log["items"][arm] = dict(
                status="ok",
                final=digest(folder / "final256.png"),
                control=digest(folder / "control512.png"),
                alpha=digest(folder / "alpha.npy"),
            )
        except Exception as exc:
            log["items"][arm].update(status="failed", reason=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            save_json(dest / "generation.json", log)
    for key in ("control", "alpha"):
        if log["items"]["null"][key] != log["items"]["official_target"][key]:
            raise ValueError(f"Paired {key} differs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    torch.set_num_threads(4)
    generate(parser.parse_args().output)
