"""Generate only four shared first-pass portraits on the locked stratified Pins Val sample."""

import argparse
import json
import time
from pathlib import Path

from .isolation import isolate

if __name__ == "__main__":
    isolate()

import cv2
import torch
from PIL import Image

from facial_recog.datasets.manifest import selected_indices
from facial_recog.datasets.transforms import clip_box
from facial_recog.preprocessing.face_geometry import (
    MediaPipeFaceLandmarker,
    load_geometry,
    source_image_to_canvas,
    source_to_canvas_box,
    source_to_canvas_points,
)

from .adapter import LivePortrait, eye_map, motion_mask, place, warp
from .generate import CACHE, proxy_cache
from .protocol import (
    GEOM,
    PINS,
    ROOT,
    accounting,
    check,
    choose,
    digest,
    draw,
    inputs,
    load_png,
    read,
    write,
)
from .selector import Selector, detect

SUBSET = ROOT / "controlnet_organs512_subset384/selection.json"
SUBSET_SHA = "413624ee22229f884149d2a92c3a476eb24c085d8b4d4804bf1b08689c8f5744"
CACHE_SHA = "db0237dbea5eb3122bcf4a134681dee642ff7dcfa1262fbd2946622a742d2e9f"
REPORT = ROOT / "portrait_val384"
OUTPUT = Path("outputs/val/anonymized/portrait_val384")
CAND = OUTPUT / "candidates"
ARMS = ("first", "four")
WORKERS = 4
DETECTOR = "checkpoints/external/mediapipe/face_landmarker.task"


def cohort():
    check(SUBSET, SUBSET_SHA)
    full, _, _ = inputs()
    indices = selected_indices(SUBSET, full)
    if len(indices) != 384:
        raise ValueError("Missing stratified samples")
    return full, indices


def decide_drafts(rows):
    if [r["slot"] for r in rows] != [0, 1, 2, 3] or any(r["corrected"] for r in rows):
        raise ValueError("Expected exactly four uncorrected drafts")
    first = rows[0]
    return dict(
        first=dict(
            slot=0 if first.get("png") else None, status="ok" if first["valid"] else "incomplete"
        ),
        four=choose(rows),
    )


def verify(row, i, path):
    expected = draw(i)
    if (row["input"], row["full_index"], row["proxies"]) != (path, i, expected):
        raise ValueError("Wrong source or proxy draw")
    if decide_drafts(row["candidates"]) != row["choices"]:
        raise ValueError("Wrong selection")
    for slot, r in enumerate(row["candidates"]):
        if r["proxy"] != expected[slot] or (not r["valid"] and not r.get("failure")):
            raise ValueError("Invalid proxy or missing failure reason")
        if "png" in r:
            if r["png"] != f"{i}/{slot}.png":
                raise ValueError("Draft file mismatch")
            load_png(CAND / r["png"], r["sha256"])
        elif r["valid"]:
            raise ValueError("Missing valid draft PNG")


def source(path):
    gp = GEOM / Path(path).with_suffix(".npz")
    src = Path(PINS["root"]) / path
    g = load_geometry(gp)
    if tuple(g.canvas_size) != (256, 256):
        raise ValueError("Wrong canvas")
    canvas = source_image_to_canvas(Image.open(src).convert("RGB"), g)
    points = source_to_canvas_points(g.landmarks[:, :2], g)
    five = source_to_canvas_points(g.five_points, g)
    box = clip_box(source_to_canvas_box(g.face_box, g), (256, 256))
    return canvas, points, five, box, digest(src) + digest(gp)


def generate(i, path, proxies, lp, selector, root):
    start = time.perf_counter()
    canvas, points, five, box, signature = source(path)
    crop, _ = lp.crop(points)
    driver = lp.encode(canvas, crop)
    target = driver["exp"]
    row = dict(
        input=path,
        full_index=i,
        proxies=draw(i),
        source_geometry_digest=signature,
        box=list(map(int, box)),
        five=five.tolist(),
        crop=crop.tolist(),
        target=target.flatten().tolist(),
        candidates=[],
    )
    folder = root / str(i)
    folder.mkdir(parents=True, exist_ok=False)
    ref = None
    mask = motion_mask().cuda()
    for slot, p in enumerate(row["proxies"]):
        proxy = proxies[p]
        r = dict(slot=slot, proxy=p, proxy_seed=proxy["seed"], corrected=False, valid=False)
        row["candidates"].append(r)
        try:
            exp = torch.where(mask, target, proxy["motion"]["exp"])
            r["expression"] = exp.flatten().tolist()
            raw = lp.render(proxy["motion"], driver, exp)
            high = place(raw, proxy["inverse"], proxy["rgb"])
            eyes = detect(selector.detector, high).five_points
            mapping = eye_map(eyes, five)
            y = warp(high, mapping, 256, cv2.BORDER_REPLICATE)
            file = folder / f"{slot}.png"
            with file.open("xb") as stream:
                Image.fromarray(y).save(stream, format="PNG")
            r.update(png=str(file.relative_to(root)), sha256=digest(file), mapping=mapping.tolist())
            y = load_png(file, r["sha256"])
            if slot == 0:
                row["first_ms"] = (time.perf_counter() - start) * 1000
            if ref is None:
                ref = selector.measure(canvas, five, box, points)
                row["landmarks"] = ref[3].tolist()
            r.update(selector.score(ref, selector.measure(y, five, box, points)))
        except ValueError as e:
            r["failure"] = str(e)
    row["choices"] = decide_drafts(row["candidates"])
    torch.cuda.synchronize()
    row["ms"] = (time.perf_counter() - start) * 1000
    return row


def metadata():
    check(CACHE / "cache.json", CACHE_SHA)
    cache = read(CACHE / "cache.json")
    for f, h in cache["files"].items():
        check(f, h)
    return cache


@torch.inference_mode()
def worker(shard):
    full, ix = cohort()
    cache = metadata()
    smoke = shard is None
    name = "smoke" if smoke else f"shard{shard}"
    root = REPORT / "smoke" if smoke else OUTPUT
    if smoke:
        root.mkdir(parents=True, exist_ok=False)
    else:
        check(REPORT / "smoke/complete.json", read(OUTPUT / "plan.json")["smoke"])
        check(__file__, read(OUTPUT / "plan.json")["code"])
    start = time.time()
    with MediaPipeFaceLandmarker(DETECTOR) as det, (root / f"{name}.jsonl").open("x") as log:
        lp = LivePortrait()
        selector = Selector(det)
        proxies = proxy_cache(lp, det, False)
        selector.restore(CACHE / "calibration.npz", cache["sha256"])
        torch.cuda.reset_peak_memory_stats()
        for i in ix[:1] if smoke else ix[shard::WORKERS]:
            try:
                row = generate(i, full[i].path, proxies, lp, selector, root / "candidates")
            except Exception as e:
                print(json.dumps(dict(input=full[i].path, full_index=i, failure=str(e))), file=log)
                raise
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print(i, round(row["ms"]), row["choices"], flush=True)
    write(
        root / ("complete.json" if smoke else f"{name}.json"),
        dict(
            code=digest(__file__),
            start=start,
            end=time.time(),
            log=digest(root / f"{name}.jsonl"),
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        ),
    )


def start():
    _, ix = cohort()
    smoke = REPORT / "smoke"
    done = read(smoke / "complete.json")
    check(__file__, done["code"])
    check(smoke / "smoke.jsonl", done["log"])
    probe = read(smoke / "smoke.jsonl")
    if probe["full_index"] != ix[0] or any(not c["valid"] for c in probe["candidates"]):
        raise ValueError("Smoke did not produce all four valid drafts")
    OUTPUT.mkdir(parents=True, exist_ok=False)
    write(
        OUTPUT / "plan.json",
        dict(
            code=digest(__file__),
            subset=SUBSET_SHA,
            cache=CACHE_SHA,
            smoke=digest(smoke / "complete.json"),
            draws=[draw(i) for i in ix],
        ),
    )


def freeze():
    full, ix = cohort()
    plan = read(OUTPUT / "plan.json")
    check(__file__, plan["code"])
    workers = []
    by_index = {}
    for s in range(WORKERS):
        info = read(OUTPUT / f"shard{s}.json")
        log = OUTPUT / f"shard{s}.jsonl"
        check(log, info["log"])
        check(__file__, info["code"])
        workers.append(info)
        for line, i in zip(log.read_text().splitlines(), ix[s::WORKERS], strict=True):
            row = json.loads(line)
            verify(row, i, full[i].path)
            by_index[i] = row
    rows = [by_index[i] for i in ix]
    if [r["proxies"] for r in rows] != plan["draws"]:
        raise ValueError("Draw plan changed")
    counts = {key: accounting(rows, key) for key in ARMS}
    file = REPORT / "selection.json"
    write(
        file,
        dict(
            split="val",
            coordinate_space="geometry_canvas",
            canvas_size=[256, 256],
            arms=ARMS,
            workers=workers,
            counts=counts,
            items=rows,
        ),
    )
    write(
        REPORT / "frozen.json",
        dict(
            selection_sha256=digest(file),
            plan=digest(OUTPUT / "plan.json"),
            subset=SUBSET_SHA,
            cache=CACHE_SHA,
            code=digest(__file__),
        ),
    )
    print(counts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["smoke", "start", "freeze", *map(str, range(WORKERS))])
    stage = ap.parse_args().stage
    cv2.setNumThreads(0)
    torch.set_num_threads(2)
    if stage == "start":
        start()
    elif stage == "freeze":
        freeze()
    else:
        worker(None if stage == "smoke" else int(stage))
