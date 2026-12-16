"""Rerender independent trials of the three escalation policies from raw files."""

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

from facial_recog.preprocessing.face_geometry import MediaPipeFaceLandmarker

from .. import direct384 as direct
from ..protocol import FIXED, PINS, check, digest, load_png, write
from ..subset384 import DETECTOR
from . import (
    cascade,
    file_control,
    file_latency,
    generate,
    graph_latency,
    latency,
    pipeline,
    sources,
)


def render(pipe, src, index, arm, detector, workers):
    """Production path. Selection can only see the budgets it actually renders."""
    if arm not in cascade.NEW:
        raise ValueError("Unexpected mode")
    half = pipe.run(src, index, "scout", detector, workers)
    parts = [half]
    short = half[-1]["proposals"]
    chosen, request = cascade.request(short)
    if arm == "Union" or (arm == "Cascade" and request):
        more = pipe.run(src, index, "standard", detector, workers)
        if not np.array_equal(half[3], more[3]):
            raise ValueError("Mismatched support")
        parts.append(more)
        _, chosen = cascade.combine(short, chosen, more[-1]["proposals"])
    return parts, chosen


def trial(pipe, path, index, arm, detector, pool, target):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    src = file_latency.raw_source(path, detector)
    torch.cuda.synchronize()
    ready = time.perf_counter()
    parts, chosen = render(pipe, src, index, arm, detector, pool)
    images = [y for part in parts for y in part[0]]
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - ready
    with target.open("xb") as f:
        Image.fromarray(images[chosen]).save(f, "PNG")
        f.flush()
        os.fsync(f.fileno())
    torch.cuda.synchronize()
    end = time.perf_counter()
    stats = dict(
        ms=1000 * elapsed, io_ms=1000 * (end - start), source_ms=1000 * (ready - start),
        attempted=sum(v[-1]["attempted"] for v in parts), adapted=len(images),
        expanded=parts[0][-1]["expanded"], second=len(parts) == 2,
        peak_bytes=max(v[-1]["peak_bytes"] for v in parts),
        reserved_bytes=torch.cuda.max_memory_reserved(),
    )
    return src, parts, chosen, stats


def compare(source, parts, chosen, row, expected, arm, target):
    for k, value in generate.source(row).items():
        np.testing.assert_array_equal(source[k], value)
    staged = arm == "Union" or (arm == "Cascade" and expected["extra"])
    if (len(parts) != 1 + int(staged) or expected["choices"][arm] != chosen
            or parts[0][-1]["expanded"] != expected["expanded"]
            or len(parts[0][0]) != expected["size"]):
        raise ValueError("Different budget or selected candidate")
    mask = expected["mask"]
    check(mask["png"], mask["sha256"])
    with Image.open(mask["png"]) as im:
        np.testing.assert_array_equal(np.array(im), parts[0][3])
    references = expected["proposals"][:expected["size"] + 16 * int(staged)]
    results = [y for v in parts for y in v[0]]
    proxies = [p["proxy"] for v in parts for p in v[-1]["proposals"]]
    for old, y, proxy in zip(references, results, proxies, strict=True):
        if proxy != old["proxy"]:
            raise ValueError("Different proxy")
        np.testing.assert_array_equal(y, load_png(old["png"], old["sha256"]))
    with Image.open(target) as im:
        np.testing.assert_array_equal(np.asarray(im), results[chosen])
    return dict(same_slot=True, same_result=True, same_candidates=len(results), png=digest(target))


def references(rows, first, more):
    seals = {first: digest(c.BASE / first / "frozen.json")}
    plan, items = cascade.reopen(first)
    if plan["prior"] or plan["n"] != 384 or len(items) != 384:
        raise ValueError("Need the sealed development cohort")
    if more:
        seals[more] = digest(c.BASE / more / "frozen.json")
        second, extra = cascade.reopen(more)
        if (second["prior"] != first or second["prior_sha"] != seals[first]
                or second["n"] != 2220 or len(extra) != 2220
                or second["recipe"] != plan["recipe"]):
            raise ValueError("Wrong complement or parent recipe")
        items = [*items, *extra]
    for item, src in zip(items, rows if more else rows[:384], strict=True):
        if item["input"] != src["input"] or item["full_index"] != src["full_index"]:
            raise ValueError("Source order changed")
    return items, seals


PROFILES = {"combined": cascade.NEW, "compact": cascade.NEW, "scout": ("ScoutOld",)}


def install_graphs(pipe, profile):
    """Measure memory without changing precision, batch sizes or any decisions."""
    if profile not in PROFILES:
        raise ValueError("Unknown memory profile")
    graphs = graph_latency.accelerate(pipe)
    if profile == "compact":
        # Keep the smaller networks recorded. Let decoder batches of 2, 4 and 8
        # reuse the default allocator instead of retaining three private pools.
        decoder = graphs.pop("decoder")
        if pipe.engine.lp.decoder is not decoder or decoder.entries:
            raise ValueError("Decoder must be unrecorded")
        pipe.engine.lp.decoder = decoder.module
    return graphs


def run(args):
    check(DETECTOR, FIXED[Path(DETECTOR)])
    _, rows = sources.rows()
    items, seals = references(rows, args.input, args.more)
    arms = PROFILES[args.profile]
    tests = file_control.sample(rows, bool(args.more), args.smoke)
    control = next(i for i in range(384) if i not in direct.RANDOM + generate.SMOKE + tests)
    root, folder = [c.local(p / args.name) for p in (c.BASE, c.IMAGES)]
    root.mkdir(exist_ok=False)
    folder.mkdir(exist_ok=False)
    write(root / "plan.json", dict(
        code=digest(__file__), graph=digest(graph_latency.__file__), source=seals[args.input],
        sampling=digest(file_control.__file__), sources=seals, smoke=args.smoke,
        raw=digest(file_latency.__file__), control=control, tests=tests, arms=list(arms),
        profile=args.profile,
    ))
    start = time.perf_counter()
    pipe = pipeline.Pipeline("dpp_main", learned=True)
    graphs = install_graphs(pipe, args.profile)
    init = time.perf_counter() - start
    log = {k: [] for k in arms}
    with MediaPipeFaceLandmarker(DETECTOR) as detector, ThreadPoolExecutor(max_workers=4) as pool:
        for j, i in enumerate([control, *tests]):
            row = rows[i]
            shift = j % len(arms)
            for arm in arms[shift:] + arms[:shift]:
                file = folder / f"{j:03}_{arm}.png"
                src, parts, slot, stats = trial(
                    pipe, Path(PINS["root"]) / row["input"], row["full_index"],
                    arm, detector, pool, file,
                )
                stats.update(compare(src, parts, slot, row, items[i], arm, file))
                if j:
                    log[arm].append(stats)
                del src, parts
            if not j:
                for g in graphs.values():
                    g.locked = True
                warm = time.perf_counter() - start - init
    summary = {k: dict(
        **latency.stats(group), second=float(np.mean([v["second"] for v in group])),
        reserved_mib=max(v["reserved_bytes"] for v in group) / 2**20,
        source_ms=float(np.mean([v["source_ms"] for v in group])),
    ) for k, group in log.items()}
    for key, seal in seals.items():
        check(c.BASE / key / "frozen.json", seal)
    write(root / "latency.json", dict(
        plan=digest(root / "plan.json"), load_s=init, warmup_s=warm, rows=log, summary=summary,
        graphs={k: len(v.entries) for k, v in graphs.items()},
    ))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", type=c.name)
    ap.add_argument("--input", default="dpp_route_dev", type=c.name)
    ap.add_argument("--more", type=c.name, help="Also verify the complement and sample 128")
    ap.add_argument("--profile", choices=tuple(PROFILES), default="combined",
                    help="All graphs, eager decoder (compact), or standalone ScoutOld (scout)")
    ap.add_argument("--smoke", action="store_true")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    run(ap.parse_args())
