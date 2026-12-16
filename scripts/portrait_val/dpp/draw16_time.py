"""Raw-file Draw16 timing. Every finalist and the saved winner must reproduce."""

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

from facial_recog.preprocessing.face_geometry import MediaPipeFaceLandmarker

from .. import direct384 as direct
from ..protocol import FIXED, PINS, check, digest, write
from ..subset384 import DETECTOR
from . import (
    cascade_time,
    draw16,
    file_control,
    file_latency,
    generate,
    graph_latency,
    latency,
    sources,
)


def compare(source, parts, slot, row, ref, target):
    part, = parts
    t = part[-1]
    if ref["choices"] != {draw16.ARM: slot} or t["choices"] != {"Scout": ref["scout_slot"]}:
        raise ValueError("Different Scout or Draw16 choice")
    for field in ("shortlist", "drafts", "prior", "unrestricted"):
        if t[field] != ref[field]:
            raise ValueError("Draw16 trace mismatch")
    output = (*part[:-1], dict(t, choices={draw16.ARM: slot}))
    return file_latency.compare(source, row, output, ref, draw16.ARM, target)


def run(args):
    os.umask(0o077)
    check(DETECTOR, FIXED[Path(DETECTOR)])
    _, rows = sources.rows()
    plan, items = draw16.reopen(args.dev, rows)
    if plan["prior"] or plan["n"] != 384:
        raise ValueError("Expected the development panel")
    seals = {args.dev: digest(c.BASE / args.dev / "frozen.json")}
    if args.more:
        parent, rest = draw16.reopen(args.more, rows)
        if parent["prior_run"] != args.dev or parent["prior"] != seals[args.dev]:
            raise ValueError("Different parent")
        seals[args.more] = digest(c.BASE / args.more / "frozen.json")
        items.extend(rest)
    tests = file_control.sample(rows, bool(args.more), args.smoke)
    warmup = next(i for i in range(384) if i not in tests + direct.RANDOM + generate.SMOKE)
    dest, folder = [c.local(base / args.name) for base in (c.BASE, c.IMAGES)]
    dest.mkdir(exist_ok=False)
    folder.mkdir(exist_ok=False)
    write(dest / "plan.json", dict(
        source=seals, control=warmup, tests=tests, smoke=args.smoke, code=digest(__file__),
        trial=digest(cascade_time.__file__), sample=digest(file_control.__file__),
    ))
    start = time.perf_counter()
    pipe = draw16.Draw16("dpp_main", learned=True)
    graphs = graph_latency.accelerate(pipe)
    load = time.perf_counter() - start
    records = []
    with MediaPipeFaceLandmarker(DETECTOR) as detector, ThreadPoolExecutor(max_workers=4) as pool:
        for j, i in enumerate([warmup, *tests]):
            row = rows[i]
            path = Path(PINS["root"]) / row["input"]
            file = folder / f"{j:03}.png"
            src, parts, slot, stats = cascade_time.trial(
                pipe, path, row["full_index"], "ScoutOld", detector, pool, file,
            )
            stats.update(compare(src, parts, slot, row, items[i], file))
            if j:
                records.append(stats)
            else:
                for graph in graphs.values():
                    graph.locked = True
                warm = time.perf_counter() - start - load
            del src, parts
    for k, seal in seals.items():
        check(c.BASE / k / "frozen.json", seal)
    summary = dict(
        **latency.stats(records), source_ms=float(np.mean([t["source_ms"] for t in records])),
        reserved_mib=max(v["reserved_bytes"] for v in records) / 2**20,
    )
    write(dest / "latency.json", dict(
        plan=digest(dest / "plan.json"), load_s=load, warmup_s=warm, rows=records,
        summary={draw16.ARM: summary}, graphs={k: len(v.entries) for k, v in graphs.items()},
    ))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", type=c.name)
    ap.add_argument("dev", type=c.name)
    ap.add_argument("--more", type=c.name)
    ap.add_argument("--smoke", action="store_true")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    run(ap.parse_args())
