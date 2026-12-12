"""Execute cache, ten, then fifty in separate runs. No formal evaluation allowed."""

import argparse
import json
import time
from pathlib import Path

from .isolation import isolate

if __name__ == "__main__":
    isolate()

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from facial_recog.datasets.transforms import clip_box
from facial_recog.preprocessing.face_geometry import (
    MediaPipeFaceLandmarker,
    load_geometry,
    source_image_to_canvas,
    source_to_canvas_box,
    source_to_canvas_points,
)

from .adapter import LivePortrait, corrected, eye_map, motion_mask, place, warp
from .protocol import (
    ARMS,
    BANK,
    GEOM,
    LOCK,
    OUT,
    PINS,
    REPORT,
    SEED,
    accounting,
    check,
    decide,
    digest,
    draw,
    inputs,
    load_png,
    read,
    verify_row,
    write,
)
from .selector import Selector, detect

CACHE = Path("data/processed/portrait_val")
CAND = OUT / "candidates"


def proxy_cache(lp, det, build):
    metadata = read(BANK / "manifest.json")["items"]
    if len(metadata) != 64:
        raise ValueError("Expected v2 bank")
    result = []
    for i, item in enumerate(metadata):
        original = BANK / f"proxy_{i:03}.png"
        check(original, item["image_sha256"])
        rgb = np.array(Image.open(original).convert("RGB"))
        path = CACHE / f"{i}.pt"
        if build:
            g = detect(det, rgb)
            forward, inverse = lp.crop(g.landmarks)
            motion = lp.encode(rgb, forward, appearance=True)
            with path.open("xb") as f:
                torch.save(
                    dict(
                        forward=torch.tensor(forward),
                        inverse=torch.tensor(inverse),
                        eyes=torch.tensor(g.five_points),
                        **motion,
                    ),
                    f,
                )
        cached = torch.load(path, weights_only=True, map_location="cpu")
        entry = {k: cached.pop(k).numpy() for k in ("forward", "inverse", "eyes")}
        result.append(
            dict(
                **entry, rgb=rgb, seed=item["seed"], motion={k: v.cuda() for k, v in cached.items()}
            )
        )
    return result


def save_render(folder, slot, raw, proxy, five, det, mapping=None):
    high = place(raw, proxy["inverse"], proxy["rgb"])
    if mapping is None:
        eyes = detect(det, high).five_points
        mapping = eye_map(eyes, five)
    canvas = warp(high, mapping, 256, cv2.BORDER_REPLICATE)
    file = folder / f"{slot}.png"
    with file.open("xb") as f:
        Image.fromarray(canvas).save(f, format="PNG")
    sha = digest(file)
    return (
        load_png(file, sha),
        mapping,
        dict(png=str(file.relative_to(CAND)), sha256=sha, mapping=mapping.tolist()),
    )


def generate_one(index, path, proxies, lp, selector, debug):
    start = time.perf_counter()
    folder = CAND / str(index)
    folder.mkdir(parents=True, exist_ok=False)
    gp = GEOM / Path(path).with_suffix(".npz")
    src = Path(PINS["root"]) / path
    g = load_geometry(gp)
    canvas = source_image_to_canvas(Image.open(src).convert("RGB"), g)
    points = source_to_canvas_points(g.landmarks[:, :2], g)
    five = source_to_canvas_points(g.five_points, g)
    box = clip_box(source_to_canvas_box(g.face_box, g), (256, 256))
    transform, inverse = lp.crop(points)
    driver = lp.encode(canvas, transform, appearance=True)
    row = dict(
        full_index=index,
        input=path,
        source_geometry_digest=digest(src) + digest(gp),
        box=list(map(int, box)),
        five=five.tolist(),
        crop=transform.tolist(),
        proxies=draw(index),
        self={},
        candidates=[],
    )
    if debug:
        Image.fromarray(warp(canvas, transform, 512)).save(folder / "driver.png")
    det = selector.detector
    try:
        self_rgb = lp.render(driver, driver, driver["exp"])
        _, _, row["self"] = save_render(
            folder, "self", self_rgb, dict(inverse=inverse, rgb=np.zeros_like(canvas)), five, det
        )
    except ValueError as e:
        row["self"]["failure"] = str(e)
    # Use the cached source mesh for the crop, fresh source points for the redetected view.
    try:
        ref = selector.measure(canvas, five, box, points)
        row["landmarks"] = ref[3].tolist()
    except ValueError as e:
        ref = None
        row["reference_failure"] = str(e)
    target = driver["exp"]
    mask = motion_mask().cuda()
    for j, p in enumerate(row["proxies"]):
        proxy = proxies[p]
        draft = torch.where(mask, target, proxy["motion"]["exp"])
        mapping = observed = None
        for step in range(2):
            slot = j + step * 4
            record = dict(
                slot=slot, proxy=p, proxy_seed=proxy["seed"], corrected=bool(step), valid=False
            )
            row["candidates"].append(record)
            try:
                if step and observed is None:
                    raise ValueError("missing_draft")
                exp = corrected(draft, target, observed, selector.bound) if step else draft
                record["expression"] = exp.flatten().tolist()
                raw = lp.render(proxy["motion"], driver, exp)
                if debug and j == 0 and not step:
                    Image.fromarray(raw).save(folder / "raw.png")
                y, mapping, info = save_render(folder, slot, raw, proxy, five, det, mapping)
                record.update(info)
                if not step:
                    observed = lp.encode(y, transform)["exp"]
                    record["observed"] = observed.flatten().tolist()
                if ref is None:
                    raise ValueError("missing_source_view")
                record.update(selector.score(ref, selector.measure(y, five, box, points)))
            except ValueError as e:
                record["failure"] = str(e)
    row["target"] = target.flatten().tolist()
    row["candidates"].sort(key=lambda r: r["slot"])
    row["choices"] = decide(row["candidates"])
    verify_row(row, index, path)
    torch.cuda.synchronize()
    row["ms"] = (time.perf_counter() - start) * 1000
    return row


def panel(items, destination, debug):
    labels = ["Source", "Self", "First", "Pick 4", "Pick 8"]
    if debug:
        labels += ["Driver crop", "Proxy crop", "Raw draft", "Fixed box"]
    tile = 160
    page = Image.new("RGB", (len(labels) * tile, len(items) * tile + 22), "white")
    draw_text = ImageDraw.Draw(page)
    for j, name in enumerate(labels):
        draw_text.text((j * tile + 4, 4), name, fill="black")
    for i, row in enumerate(items):
        folder = CAND / str(row["full_index"])
        g = load_geometry(GEOM / Path(row["input"]).with_suffix(".npz"))
        x = source_image_to_canvas(Image.open(Path(PINS["root"]) / row["input"]).convert("RGB"), g)
        images = [Image.fromarray(x)]
        for key in ARMS:
            if key == "self":
                r = row["self"]
            else:
                slot = row["choices"][key]["slot"]
                r = {} if slot is None else row["candidates"][slot]
            images.append(
                Image.fromarray(load_png(CAND / r["png"], r["sha256"]))
                if "png" in r
                else Image.new("RGB", (256, 256), "gray")
            )
        if debug:
            p = row["proxies"][0]
            transform = torch.load(CACHE / f"{p}.pt", weights_only=True, map_location="cpu")[
                "forward"
            ]
            proxy = np.array(Image.open(BANK / f"proxy_{p:03}.png").convert("RGB"))
            marked = images[2].copy()
            pen = ImageDraw.Draw(marked)
            pen.rectangle(row["box"], outline="lime", width=2)
            for a, b in row["five"]:
                pen.ellipse((a - 2, b - 2, a + 2, b + 2), fill="yellow")
            images.extend(
                [
                    Image.open(folder / "driver.png"),
                    Image.fromarray(warp(proxy, transform.numpy(), 512)),
                    Image.open(folder / "raw.png")
                    if (folder / "raw.png").exists()
                    else Image.new("RGB", (512, 512)),
                    marked,
                ]
            )
        for j, img in enumerate(images):
            page.paste(
                img.resize((tile, tile), Image.Resampling.LANCZOS), (j * tile, i * tile + 22)
            )
    page.save(destination)


@torch.inference_mode()
def run(stage, detector):
    full, ten, fifty = inputs()
    paths = {i: full[i].path for i in fifty}
    lp = LivePortrait()
    selector = Selector(detector)
    build = stage == "cache"
    if build:
        CACHE.mkdir(parents=True, exist_ok=False)
    else:
        meta = read(CACHE / "cache.json")
        for f, h in meta["files"].items():
            check(f, h)
    proxies = proxy_cache(lp, detector, build)
    calibration = CACHE / "calibration.npz"
    if build:
        meta = selector.calibrate(lp, proxies, calibration)
        meta["files"] = {
            str(p): digest(p)
            for p in [
                *CACHE.glob("*.pt"),
                LOCK,
                BANK / "manifest.json",
                *[
                    Path(__file__).with_name(m + ".py")
                    for m in ("adapter", "selector", "protocol", "generate", "isolation")
                ],
            ]
        }
        write(CACHE / "cache.json", meta)
        print("calibration", meta["thresholds"])
        return
    selector.restore(calibration, meta["sha256"])
    smoke = stage == "ten"
    used = {}
    if not smoke:
        prior = read(REPORT / "ten.json")
        if (
            prior["cache"] != digest(CACHE / "cache.json")
            or [r["full_index"] for r in prior["items"]] != ten
        ):
            raise ValueError("Invalid smoke cohort")
        for row in prior["items"]:
            i = row["full_index"]
            verify_row(row, i, paths[i])
            for r in [row["self"], *row["candidates"]]:
                if "png" in r:
                    load_png(CAND / r["png"], r["sha256"])
            used[i] = row
    OUT.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    with (OUT / f"{stage}.jsonl").open("x") as log:
        for i in ten if smoke else fifty:
            if i in used:
                continue
            try:
                row = generate_one(i, paths[i], proxies, lp, selector, smoke)
            except Exception as e:
                print(json.dumps(dict(full_index=i, input=paths[i], failure=str(e))), file=log)
                raise
            used[i] = row
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print(
                i,
                round(row["ms"]),
                [r.get("failure", "ok") for r in row["candidates"]],
                row.get("reference_failure", ""),
                flush=True,
            )
    items = [used[i] for i in (ten if smoke else fifty)]
    counts = {key: accounting(items, key) for key in ARMS[1:]}
    counts["self"] = dict(attempts=len(items), failed=sum("png" not in r["self"] for r in items))
    result = dict(
        split="val",
        coordinate_space="geometry_canvas",
        canvas_size=[256, 256],
        seed=SEED,
        cache=digest(CACHE / "cache.json"),
        counts=counts,
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        items=items,
    )
    output = REPORT / ("ten.json" if smoke else "selection.json")
    write(output, result)
    print(counts, flush=True)
    panel([used[i] for i in ten], REPORT / ("check10.png" if smoke else "comparison.png"), smoke)
    if not smoke:
        write(
            REPORT / "frozen.json",
            dict(
                selection_sha256=digest(output),
                smoke_sha256=digest(REPORT / "ten.json"),
                panel_sha256=digest(REPORT / "comparison.png"),
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("cache", "ten", "fifty"))
    torch.set_num_threads(2)
    cv2.setNumThreads(0)
    with MediaPipeFaceLandmarker("checkpoints/external/mediapipe/face_landmarker.task") as det:
        run(parser.parse_args().stage, det)
