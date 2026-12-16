"""Render raw Pins Val files without opening any prior outputs or evaluations."""

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..anon import contract as c

if __name__ == "__main__":
    c.protect()

import cv2
import numpy as np
import torch

from facial_recog.datasets.manifest import read_manifest
from facial_recog.preprocessing.face_geometry import MediaPipeFaceLandmarker

from ..protocol import FIXED, GEOM, PINS, check, digest, load_png, write
from ..subset384 import DETECTOR
from . import (
    cascade,
    cascade_time,
    eye_stage,
    file_control,
    file_latency,
    graph_latency,
    pipeline,
    rank,
)

ROSTER = "2f0c24189cd048dd516eafbbe5f135219c1318f247d8f8a51968d2e05e34a301"
FIXED_MODES = {"Fixed" + k: k for k in file_control.STANDARD}
MODES = (*file_latency.NAMES, *cascade.NEW, *file_control.STANDARD, "Refined", *FIXED_MODES)


def roster():
    """The effective Val order determines the seeds for the fixed draws."""
    manifest = Path(PINS["manifest"])
    check(manifest, FIXED[manifest])
    rows = read_manifest(manifest, "val")
    paths = [r.path for r in rows if (GEOM / Path(r.path).with_suffix(".npz")).is_file()]
    sha = hashlib.sha256(json.dumps(paths, ensure_ascii=False).encode()).hexdigest()
    if len(set(paths)) != 2604 or len(paths) != 2604 or sha != ROSTER:
        raise ValueError("Effective Val roster changed")
    return paths


def requests(arm, indices):
    if arm not in MODES:
        raise ValueError("Expected a deployable D++ policy")
    if (not indices or len(set(indices)) != len(indices)
            or any(type(i) is not int or not 0 <= i < 2604 for i in indices)):
        raise ValueError("Expected unique zero-based V indices from 0 through 2603")
    return "dpp_fixed" if arm in FIXED_MODES else "dpp_main"


def block_archives(*roots):
    allowed = {r.resolve() for r in roots}

    def guard(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            path = Path(os.fsdecode(args[0])).resolve()
            if "outputs" in path.parts and path.parent not in allowed:
                raise PermissionError("This command does not consume other experiments")

    return guard


def init(arm, model):
    if arm in file_latency.NAMES:
        pipe = eye_stage.ScoutEye(model, learned=arm != "Fast", refined=arm == "ScoutEye")
        graph_latency.accelerate(pipe)
    else:
        pipe = pipeline.Pipeline(model, learned=arm in cascade.NEW, refined=arm == "Refined")
        if arm in cascade.NEW:
            cascade_time.install_graphs(pipe, "scout" if arm == "ScoutOld" else "compact")
    return pipe


def render(pipe, arm, src, i, detector, workers, target):
    """Use the timed render paths. No frozen winners, previous geometry or pixel cache."""
    if arm in cascade.NEW:
        raw, parts, slot, stats = cascade_time.trial(pipe, src, i, arm, detector, workers, target)
    elif arm in file_latency.NAMES:
        raw, data, stats = file_latency.render(pipe, src, target, arm, detector, workers)
        parts, slot = [data], data[-1]["choices"][arm]
    else:
        mode = FIXED_MODES.get(arm, arm)
        file_control.render_mode(mode)
        raw, data, stats = file_control.trial(pipe, src, i, mode, detector, workers, target)
        parts, slot = [data], data[-1]["choices"][mode]

    faces = [image for part in parts for image in part[0]]
    choices = [t for part in parts for t in part[-1]["proposals"]]
    if len(faces) != stats["adapted"] or len(choices) != len(faces) or not 0 <= slot < len(faces):
        raise ValueError("Invalid candidate accounting")
    item = choices[slot]
    if item["scores"] != rank.independent_cost(item):
        raise ValueError("Missing final independent checks")
    sha = digest(target)
    rgb = load_png(target, sha)
    np.testing.assert_array_equal(rgb, faces[slot])
    alpha = parts[0][3]
    if alpha.shape != (256, 256) or not alpha.any():
        raise ValueError("Missing support")
    np.testing.assert_array_equal(rgb[alpha == 0], raw["src"][alpha == 0])
    return dict(
        v=i, png=target.name, sha256=sha, attempted=stats["attempted"], adapted=len(faces),
        expanded=stats["expanded"], second=len(parts) == 2, review=rank.extend(item),
    )


def run(args):
    os.umask(0o077)
    model = requests(args.arm, args.v)
    run = c.name("dpp_infer_" + c.name(args.name))
    reports, images = [c.local(parent / run) for parent in (c.BASE, c.IMAGES)]
    if reports.exists() or images.exists():
        raise FileExistsError("Choose a new inference name")
    sys.addaudithook(block_archives(reports, images))
    check(DETECTOR, FIXED[Path(DETECTOR)])
    paths = roster()
    reports.mkdir(parents=True, exist_ok=False)
    images.mkdir(parents=True, exist_ok=False)
    plan = reports / "plan.json"
    code = [__file__, pipeline.__file__, rank.__file__, cascade.__file__, eye_stage.__file__,
            file_control.__file__, file_latency.__file__, cascade_time.__file__,
            graph_latency.__file__]
    write(plan, dict(
        split="val", order=ROSTER, arm=args.arm, v=args.v, model=model,
        best=digest(c.CKPT / model / "best.pt"), code={Path(f).name: digest(f) for f in code},
    ))
    pipe = init(args.arm, model)
    records = []
    with MediaPipeFaceLandmarker(DETECTOR) as detector, ThreadPoolExecutor(max_workers=4) as pool:
        for i in args.v:
            src = Path(PINS["root"]) / paths[i]
            file = images / f"V{i:04}.png"
            records.append(render(pipe, args.arm, src, i, detector, pool, file))
    write(reports / "complete.json", dict(plan=digest(plan), results=records))
    print(f"Completed {len(records)} images. Independent flags are not privacy guarantees.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name", type=c.name, help="New suffix for dpp_infer_<name>")
    ap.add_argument("arm", choices=MODES)
    ap.add_argument("v", nargs="+", type=int, help="Zero-based effective Val index (V, not #)")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    run(ap.parse_args())
