"""Reproduce Draw16 from raw Val inputs, without access to any earlier outputs."""

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..anon import contract as c

if __name__ == "__main__":
    c.protect()

import cv2
import torch

from facial_recog.preprocessing.face_geometry import MediaPipeFaceLandmarker

from ..protocol import FIXED, PINS, check, digest, write
from ..subset384 import DETECTOR
from . import cascade, cascade_time, draw16, file_latency, graph_latency, infer, pipeline, rank

# Draw16 differs from ScoutOld only in the shortlist, never the post-render rule.
FINAL = "ScoutOld"


def run(name, indices):
    os.umask(0o077)
    model = infer.requests(FINAL, indices)
    run_name = c.name("dpp_infer_" + c.name(name))
    reports, images = [c.local(parent / run_name) for parent in (c.BASE, c.IMAGES)]
    if reports.exists() or images.exists():
        raise FileExistsError("Choose a new inference name")
    sys.addaudithook(infer.block_archives(reports, images))
    check(DETECTOR, FIXED[Path(DETECTOR)])
    paths = infer.roster()
    reports.mkdir(parents=True, exist_ok=False)
    images.mkdir(parents=True, exist_ok=False)
    plan = reports / "plan.json"
    code = (infer, pipeline, rank, cascade, draw16, file_latency, cascade_time, graph_latency)
    files = [Path(__file__), *(Path(m.__file__) for m in code)]
    write(plan, dict(
        split="val", order=infer.ROSTER, arm=draw16.ARM, v=indices, model=model,
        best=digest(c.CKPT / model / "best.pt"), code={f.name: digest(f) for f in files},
    ))
    pipe = draw16.Draw16(model, learned=True)
    graph_latency.accelerate(pipe)
    records = []
    with MediaPipeFaceLandmarker(DETECTOR) as detector, ThreadPoolExecutor(max_workers=4) as pool:
        for i in indices:
            file = images / f"V{i:04}.png"
            src = Path(PINS["root"]) / paths[i]
            records.append(infer.render(pipe, FINAL, src, i, detector, pool, file))
    write(reports / "complete.json", dict(plan=digest(plan), results=records))
    print(f"Completed {len(records)} images. Independent flags are not privacy guarantees.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name", type=c.name)
    ap.add_argument("v", nargs="+", type=int, help="Zero-based effective Val index")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    args = ap.parse_args()
    run(args.name, args.v)
