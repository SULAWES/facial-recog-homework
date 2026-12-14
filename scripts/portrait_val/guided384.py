"""One pinned GeoAnon pair per C+ endpoint. No evaluator or candidate search."""

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path
from unittest.mock import patch

from .isolation import isolate

if __name__ == "__main__":
    isolate()

    def guard(event, args):
        if event == "import" and args[0].startswith("scripts.portrait_val.score"):
            raise PermissionError("Evaluation during generation")
        if event == "open" and isinstance(args[0], (str, bytes)):
            p = Path(os.fsdecode(args[0])).resolve()
            if "evaluation" in p.parts or "portrait_val384_direct" in p.parts:
                raise PermissionError(f"Offline evidence: {p}")
            if "facial-recog-homework" in p.parts and args[2] & (
                os.O_WRONLY | os.O_RDWR | os.O_TRUNC | os.O_CREAT | os.O_APPEND
            ):
                raise PermissionError(f"Read-only archive: {p}")

    sys.addaudithook(guard)

import cv2
import numpy as np
import torch
from PIL import Image

from facial_recog.core.config import load_runtime_config
from facial_recog.models.anonymizer import geoanon as geo
from facial_recog.models.anonymizer.geoanon_geometry import affine_chain, warp
from facial_recog.preprocessing.face_geometry import load_geometry

from . import direct384 as direct
from .protocol import BANK, GEOM, PINS, ROOT, check, digest, load_png, read, write

CONFIG = Path("configs/anonymizer/geoanon_v2.yaml")
NAME = "geoanon_guided384"
REPORT = ROOT / NAME
IMAGES = direct.IMAGES / NAME
ARMS = ("C0", "C1")
POS = "controlnet_prompt_embeds"


def to_crop(g, crop):
    # Inverse of GeoAnon.render's paste-back. The C+ eye transform is already baked in.
    sx, sy = g.source_size / g.canvas_size
    return affine_chain([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2]], crop)


def fingerprint(x):
    if isinstance(x, torch.Generator):
        return dict(device=str(x.device), seed=x.initial_seed(), state=fingerprint(x.get_state()))
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    if isinstance(x, np.ndarray):
        return dict(
            shape=list(x.shape), dtype=str(x.dtype), sha256=hashlib.sha256(x.tobytes()).hexdigest()
        )
    return x


def check_pair(left, right):
    required = {
        "initial_noise",
        "prompt_embeds",
        "negative_prompt_embeds",
        POS,
        "controlnet_negative_prompt_embeds",
        "image",
        "alpha",
        "control",
        "generator",
        "height",
        "width",
        "num_inference_steps",
        "guidance_scale",
    }
    if (
        not required <= left.keys()
        or left.keys() != right.keys()
        or {k for k in left if left[k] != right[k]} != {POS}
    ):
        raise ValueError("Expected a single positive appearance difference")
    if (
        left[POS] != left["negative_prompt_embeds"]
        or left[POS] != left["controlnet_negative_prompt_embeds"]
    ):
        raise ValueError("Expected official empty embeddings")


def bank(config, rows):
    root = direct.ARCHIVE / BANK
    meta = read(root / "manifest.json")
    assets = Path(config["asset_root"])
    version = read(assets / "verified.json")
    check("scripts/geoanon/assets.json", version["lock"])
    seeds = [s for block in read("scripts/geoanon/reviewed_seeds.json") for s in block["seeds"]]
    if (
        meta["assets"] != version
        or Path(config["proxy_bank"]) != BANK
        or len(set(seeds)) != config["proxy_count"]
        or len(seeds) != 64
    ):
        raise ValueError("Wrong proxy bank or assets")
    proxies = []
    for i, (entry, seed) in enumerate(zip(meta["items"], seeds, strict=True)):
        name = f"proxy_{i:03}"
        if (entry["proxy"], entry["seed"]) != (name, seed):
            raise ValueError("Unexpected proxy order")
        check(root / f"{name}.png", entry["image_sha256"])
        path = root / f"{name}.npz"
        check(path, entry["condition_sha256"])
        with np.load(path) as z:
            if str(z["image_sha256"]) != entry["image_sha256"]:
                raise ValueError("Unpaired proxy conditions")
            proxies.append(dict(shape=z["shape"], identity=z["identity"]))
    for r in rows:
        a = r["A"]
        if seeds[a["proxy"]] != r["candidates"][a["slot"]]["proxy_seed"]:
            raise ValueError("C+ proxy seed mismatch")
        load_png(a["png"], a["sha256"])
    return proxies, version, seeds


def target(row, config, version):
    rel = Path(row["input"]).with_suffix(".npz")
    canvas = direct.canvas(row)[0]
    g = load_geometry(GEOM / rel)
    with Image.open(Path(PINS["root"]) / row["input"]) as im:
        rgb = np.array(im.convert("RGB"))
    with np.load(direct.ARCHIVE / config["geometry_cache"] / rel) as z:
        cached = dict(z)
    expected = (
        row["source_geometry_digest"] + version["lock"] + version["face_adapter"] + "/target_v1"
    )
    coeff = cached["coeff"]
    if (
        str(cached["signature"]) != expected
        or coeff.shape != (1, 261)
        or not np.isfinite(coeff).all()
        or coeff[:, :80].any()
        or coeff[:, 144:224].any()
        or coeff[:, 227:254].any()
    ):
        raise ValueError("Unexpected source coefficients")
    matrix = to_crop(g, cached["crop"])
    # Check physical pixel centres independently of the stored C+ placement matrix.
    five = g.five_points
    xy = (five + 0.5) * (g.canvas_size / g.source_size) - 0.5
    np.testing.assert_allclose(
        cv2.transform(xy[None], matrix), cv2.transform(five[None], cached["crop"]), atol=1e-3
    )
    return (rgb, canvas, g, cached), matrix


class Appearance:
    def __init__(self, assets):
        # GeoAnon initialises the official Face-Adapter import path.
        from face_adapter.model_to_token import Image2Token
        from transformers import CLIPImageProcessor, CLIPVisionModel

        ckpt = Path(assets) / "adapter"
        self.processor = CLIPImageProcessor()
        self.vision = geo.frozen(CLIPVisionModel.from_pretrained(ckpt / "vision_encoder"))
        self.tokens = geo.frozen(Image2Token(num_layers=3))
        self.tokens.load_state_dict(torch.load(ckpt / "net_image2token.pth", map_location="cpu"))

    def __call__(self, crop):
        pixels = self.processor(images=Image.fromarray(crop), return_tensors="pt").pixel_values
        tokens = self.tokens(self.vision(pixels.cuda()).last_hidden_state).half()
        if tokens.shape != (1, 77, 768) or not tokens.isfinite().all():
            raise ValueError("Invalid C+ appearance")
        return tokens.cpu().numpy()


def render(backend, args, proxy, seed, guided):
    pipe = backend.pipe
    prepare = pipe.prepare_latents
    audit = {}

    def capture(*args, **kwargs):
        if "initial_noise" in audit:
            raise RuntimeError("Repeated latent draw")
        latent = prepare(*args, **kwargs)
        audit["initial_noise"] = fingerprint(latent)
        return latent

    def invoke(**kw):
        if audit:
            raise RuntimeError("Repeated diffusion call")
        audit.update({k: fingerprint(v) for k, v in kw.items()})
        expected = proxy["appearance"] if guided else backend.empty
        if (
            audit[POS] != fingerprint(expected)
            or audit["prompt_embeds"] != fingerprint(proxy["identity"])
            or audit["generator"]["seed"] != seed
            or audit["negative_prompt_embeds"] != fingerprint(backend.empty)
        ):
            raise ValueError("Unexpected identity, seed or prompt")
        return pipe(**kw)

    with patch.object(backend, "pipe", invoke), patch.object(pipe, "prepare_latents", capture):
        final, control, alpha = backend.render(*args, proxy, "donor" if guided else "null", seed)
    audit.update(control=fingerprint(control), alpha=fingerprint(alpha))
    return final, control, alpha, audit


def pair(i, row, config, version, seeds, proxies, backend, encoder, smoke):
    a = row["A"]
    args, matrix = target(row, config, version)
    original = args[1]
    reference = load_png(a["png"], a["sha256"])
    seed = 42 + row["full_index"]
    proxy = proxies[a["proxy"]].copy()
    rec = dict(
        index=i,
        input=row["input"],
        full_index=row["full_index"],
        A=a,
        seed=seed,
        proxy_seed=seeds[a["proxy"]],
        matrix=matrix.tolist(),
    )
    tiles = [original, reference]
    for key in ARMS:
        folder = IMAGES / key
        # An exclusive marker precedes every call. Even a crash cannot silently retry a draw.
        (folder / f"{i:03}.started").touch(exist_ok=False)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        if key == "C1":
            crop = warp(reference, matrix, 512)
            proxy["appearance"] = encoder(crop)
            rec["reference512"] = fingerprint(crop)
        final, control, alpha, audit = render(backend, args, proxy, seed, key == "C1")
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated()
        if key == "C0":
            coverage = warp(alpha, cv2.invertAffineTransform(matrix), 256)
            tiles.extend([control, np.uint8(alpha * 255)])
        else:
            check_pair(rec["C0"]["audit"], audit)
        if not np.array_equal(final[coverage == 0], original[coverage == 0]):
            raise ValueError("Changed scene outside the blend")
        tiles.append(final)
        result = direct.save(folder / f"{i:03}.png", Image.fromarray(final))
        rec[key] = dict(**result, seconds=elapsed, peak_bytes=peak, audit=audit)
    if smoke:
        tiles.insert(2, crop)
        for j, tile in enumerate(tiles):
            im = Image.fromarray(tile).convert("RGB").resize((192, 192), Image.Resampling.LANCZOS)
            smoke.paste(im, (192 * j, 192 * i))
    write(REPORT / "pairs" / f"{i:03}.json", rec)
    print(f"{i + 1}/384", *(round(rec[k]["seconds"], 3) for k in ARMS), flush=True)


def validate(items, rows):
    for i, (rec, r) in enumerate(zip(items, rows, strict=True)):
        if (rec["index"], rec["input"], rec["A"], rec["seed"]) != (
            i,
            r["input"],
            r["A"],
            42 + r["full_index"],
        ):
            raise ValueError("Row mismatch")
        check_pair(*(rec[k]["audit"] for k in ARMS))
        for k in ARMS:
            p = IMAGES / k / f"{i:03}.png"
            if str(p) != rec[k]["png"] or not p.with_suffix(".started").is_file():
                raise ValueError("Unexpected output")
            load_png(p, rec[k]["sha256"])


def sealed(rows):
    seal = read(REPORT / "frozen.json")
    for name in ("plan.json", "smoke.json", "selection.json"):
        check(REPORT / name, seal[name])
    items = read(REPORT / "selection.json")["items"]
    validate(items, rows)
    if len(items) != 384 or read(REPORT / "smoke.json")["items"] != items[:10]:
        raise ValueError("Smoke mismatch")
    return items


@torch.inference_mode()
def main(stage):
    full, ix, rows = direct.inputs()
    config = load_runtime_config(CONFIG, "geoanon")
    proxies, version, seeds = bank(config, rows)
    if len({full[j].label for j in ix}) != 102 or (
        config["steps"],
        config["guidance_scale"],
        config["seed"],
    ) != (25, 5, 42):
        raise ValueError("Protocol mismatch")
    plan = dict(
        config=config,
        assets=version,
        cplus=direct.FINAL,
        subset=direct.SUBSET_SHA,
        code={str(f): digest(f) for f in [__file__, geo.__file__, direct.__file__, CONFIG]},
    )
    first = stage == "ten"
    if first:
        REPORT.mkdir(parents=True, exist_ok=False)
        IMAGES.mkdir(parents=True, exist_ok=False)
        (REPORT / "pairs").mkdir()
        for key in ARMS:
            (IMAGES / key).mkdir()
        write(REPORT / "plan.json", plan)
        items = []
    else:
        if plan != read(REPORT / "plan.json"):
            raise ValueError("Plan drift")
        items = read(REPORT / "smoke.json")["items"]
        validate(items, rows[:10])
    print("Verified 384 inputs, 102 identities, 64 proxy files and seeds.", flush=True)
    backend = geo.GeoAnon(config)
    encoder = Appearance(config["asset_root"])
    smoke = Image.new("RGB", (7 * 192, 10 * 192)) if first else None
    end = 10 if first else len(rows)
    for i in range(len(items), end):
        pair(i, rows[i], config, version, seeds, proxies, backend, encoder, smoke)
    items = [read(REPORT / "pairs" / f"{i:03}.json") for i in range(end)]
    validate(items, rows[:end])
    if first:
        direct.save(REPORT / "smoke.png", smoke)
        write(REPORT / "smoke.json", dict(items=items))
    else:
        if read(REPORT / "smoke.json")["items"] != items[:10]:
            raise ValueError("Smoke changed")
        write(REPORT / "selection.json", dict(items=items))
        write(
            REPORT / "frozen.json",
            {n: digest(REPORT / n) for n in ("plan.json", "smoke.json", "selection.json")},
        )
        print("Sealed 384 pairs", digest(REPORT / "frozen.json"), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("ten", "rest"))
    main(p.parse_args().stage)
