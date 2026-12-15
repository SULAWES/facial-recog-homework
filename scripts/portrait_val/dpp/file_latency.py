"""Independent single-image timings from raw Val file to a synced, verified PNG."""

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..anon import contract as c

if __name__ == "__main__":
    c.protect()

import cv2
import numpy as np
import torch
from PIL import Image

from facial_recog.datasets.anonymizer import affine_theta_from_five_points
from facial_recog.datasets.transforms import clip_box
from facial_recog.preprocessing.au import libreface_alignment_quad
from facial_recog.preprocessing.face_geometry import (
    MediaPipeFaceLandmarker,
    geometry_from_landmarks,
    source_image_to_canvas,
    source_to_canvas_box,
    source_to_canvas_points,
)

from .. import direct384 as direct
from ..protocol import FIXED, PINS, check, digest, load_png, write
from ..selector import signals
from ..subset384 import DETECTOR
from . import eye_stage, generate, graph_latency, latency, sources

NAMES = ("Fast", "Scout", "ScoutEye")


def raw_source(path, detector):
    """Only the original file and detector are required. No previous geometry or proxy."""
    with Image.open(path) as image:
        rgb = image.convert("RGB")
    points = detector.detect(rgb)
    if points is None:
        raise ValueError("No face on a fixed trial. Do not drop or replace the trial.")
    g = geometry_from_landmarks(points, rgb.size)
    x = source_image_to_canvas(rgb, g)
    pts = source_to_canvas_points(g.landmarks[:, :2], g)
    five = source_to_canvas_points(g.five_points, g)
    box = clip_box(source_to_canvas_box(g.face_box, g), (256, 256))
    return dict(
        src=x, points=pts, five=five, inner=g.inner_face_mask, box=np.asarray(box, np.int32),
        shape=signals(pts).astype(np.float32), quad=libreface_alignment_quad(pts),
        theta=affine_theta_from_five_points(five, (256, 256), 160),
    )


def indices(sample, rows):
    if sample == "smoke":
        return generate.SMOKE
    if sample == "dev":
        return direct.RANDOM
    if sample != "val":
        raise ValueError("Unknown panel")
    ids = [r["full_index"] for r in rows]
    np.testing.assert_array_equal(np.sort(ids), np.arange(2604))
    return np.argsort(ids)[np.random.default_rng(42).choice(2604, 128, replace=False)].tolist()


def render(pipe, original, target, name, detector, workers):
    """No archive metadata is passed to the timed path, even for the preselection."""
    if name not in NAMES:
        raise ValueError("Expected a staged mode")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    src = raw_source(original, detector)
    decoded = time.perf_counter()
    # The two staged selectors depend on image content alone. The index is unused.
    if name == "ScoutEye":
        data = pipe.render(src, None, detector, workers)
    else:
        pipe.packs = []
        data = pipe.run(src, None, name.lower(), detector, workers)
        pipe.packs.clear()
    pixels, _, _, _, meta = data
    winner = meta["choices"][name]
    with target.open("xb") as f:
        Image.fromarray(pixels[winner]).save(f, "PNG")
        f.flush()
        os.fsync(f.fileno())
    torch.cuda.synchronize()
    end = time.perf_counter()
    stats = dict(
        ms=1000 * meta["seconds"], io_ms=1000 * (end - start),
        source_ms=1000 * (decoded - start), peak_bytes=torch.cuda.max_memory_allocated(),
        reserved_bytes=torch.cuda.max_memory_reserved(),
        **{k: meta[k] for k in ("attempted", "expanded", "adapted")},
    )
    return src, data, stats


def compare(src, row, data, expected, name, target):
    """Outside both clocks. Check geometry, every candidate pixel, metadata and disk output."""
    cached = generate.source(row)
    if set(src) != set(cached):
        raise ValueError("Changed source fields")
    for key, old in cached.items():
        np.testing.assert_array_equal(src[key], old)
    pixels, _, _, alpha, meta = data
    for field in ("attempted", "expanded", "adapted", "choices"):
        if meta[field] != expected[field]:
            raise ValueError(f"Different {field} on raw input")
    with Image.open(expected["mask"]["png"]) as im:
        np.testing.assert_array_equal(alpha, np.asarray(im))
    for y, item, old in zip(pixels, meta["proposals"], expected["proposals"], strict=True):
        for k in ("proxy", "matrix", "scores", "local"):
            if item[k] != old[k]:
                raise ValueError(f"Changed {k} for {name}")
        np.testing.assert_array_equal(y, load_png(old["png"], old["sha256"]))
    w = expected["choices"][name]
    with Image.open(target) as im:
        if im.format != "PNG" or im.mode != "RGB":
            raise ValueError("Output format drift")
        np.testing.assert_array_equal(np.asarray(im), pixels[w])
    return dict(same_candidates=len(pixels), same_slot=True, same_result=True, png=digest(target))


def archives(tag, rows, sample):
    sealed, panel = {}, {name: [] for name in NAMES}
    for part in (("dev", "more") if sample == "val" else ("dev",)):
        for key in ("Fast", "ScoutEye"):
            name = f"{tag}_{key.lower()}_{part}"
            stage = generate if key == "Fast" else eye_stage
            plan, items = stage.reopen(name, rows)
            if bool(plan["prior"]) != (part == "more"):
                raise ValueError("Wrong cohort")
            if part == "more" and plan["prior_run"] != f"{tag}_{key.lower()}_dev":
                raise ValueError("Different parent")
            sealed[name] = digest(c.BASE / name / "frozen.json")
            if key == "ScoutEye":
                parent = f"{tag}_scout_{part}"
                if plan["parent"] != parent:
                    raise ValueError("Different Scout reference")
                sealed[parent] = plan["parent_sha256"]
                # The eye extension already reopens and checks the original shortlist.
                for item in items:
                    size = 4 if item["expanded"] else 2
                    panel["Scout"].append(dict(
                        **{k: item[k] for k in ("attempted", "expanded", "mask")},
                        adapted=size, choices={"Scout": item["choices"]["Scout"]},
                        proposals=item["proposals"][:size],
                    ))
            elif plan["recipe"]["mode"] != "fast" or plan["recipe"]["model"] != "dpp_main":
                raise ValueError("Wrong Fast reference")
            panel[key].extend(items)
    return sealed, panel


def run(args):
    check(DETECTOR, FIXED[Path(DETECTOR)])
    _, rows = sources.rows()
    selected = indices(args.sample, rows)
    control = next(i for i in range(384) if i not in selected + generate.SMOKE + direct.RANDOM)
    seals, expected = archives(args.tag, rows, args.sample)
    folder = c.local(c.IMAGES / args.name)
    dest = c.local(c.BASE / args.name)
    dest.mkdir(exist_ok=False)
    folder.mkdir(exist_ok=False)
    write(dest / "plan.json", dict(
        code=digest(__file__), graphs=digest(graph_latency.__file__), seals=seals,
        control=control, indices=selected, sample=args.sample, order=NAMES,
        source="raw", sink="RGB PNG with file fsync", seed=42,
    ))
    start = time.perf_counter()
    pipe = eye_stage.ScoutEye("dpp_main", learned=True, refined=True)
    graphs = graph_latency.accelerate(pipe)
    load = time.perf_counter() - start
    records = {k: [] for k in NAMES}
    with MediaPipeFaceLandmarker(DETECTOR) as detector, ThreadPoolExecutor(max_workers=4) as pool:
        for j, i in enumerate([control, *selected]):
            shift = j % len(NAMES)
            for name in NAMES[shift:] + NAMES[:shift]:
                path = Path(PINS["root"]) / rows[i]["input"]
                file = folder / f"{j:03}_{name}.png"
                src, data, stats = render(pipe, path, file, name, detector, pool)
                stats.update(compare(src, rows[i], data, expected[name][i], name, file))
                del src, data
                if j:
                    records[name].append(stats)
            if not j:
                if not stats["adapted"] % 2:
                    raise ValueError("Warm-up did not exercise eye correction")
                for g in graphs.values():
                    g.locked = True
                warm = time.perf_counter() - start - load
            elif not j % 16:
                print(j, len(selected), round(time.perf_counter() - start, 1))
    summary = {
        k: dict(
            **latency.stats(items), source_ms=float(np.mean([t["source_ms"] for t in items])),
            reserved_mib=max(t["reserved_bytes"] for t in items) / 2**20,
        ) for k, items in records.items()
    }
    for name, seal in seals.items():
        check(c.BASE / name / "frozen.json", seal)
    write(dest / "latency.json", dict(
        plan=digest(dest / "plan.json"), gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__), load_s=load, warmup_s=warm, summary=summary, rows=records,
        graphs={k: len(v.entries) for k, v in graphs.items()},
    ))
    print(summary, digest(dest / "latency.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", type=c.name)
    ap.add_argument("sample", choices=("smoke", "dev", "val"))
    ap.add_argument("--tag", type=c.name, default="dpp")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    run(ap.parse_args())
