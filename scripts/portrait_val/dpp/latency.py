"""Independent, synchronized rerenders of locked budgets, never reused as predictions."""

import argparse
import io
import time
from concurrent.futures import ThreadPoolExecutor

from ..anon import contract as c

if __name__ == "__main__":
    c.protect()

import cv2
import numpy as np
import torch
from PIL import Image

from facial_recog.preprocessing.face_geometry import MediaPipeFaceLandmarker

from .. import direct384 as direct
from ..protocol import digest, load_png, write
from ..subset384 import DETECTOR
from . import generate, pipeline, sources


def stats(rows):
    def summary(field):
        values = np.array([t[field] for t in rows])
        if not np.isfinite(values).all() or not (values > 0).all():
            raise ValueError("Invalid latency")
        return dict(
            mean_ms=float(values.mean()), p50_ms=float(np.median(values)),
            p95_ms=float(np.percentile(values, 95)),
        )

    if not rows:
        raise ValueError("Missing trials")
    return dict(
        n=len(rows), model=summary("ms"), with_io=summary("io_ms"),
        peak_mib=max(t["peak_bytes"] for t in rows) / 2**20,
        attempted=float(np.mean([t["attempted"] for t in rows])),
        adapted=float(np.mean([t["adapted"] for t in rows])),
        fallback=float(np.mean([t["expanded"] for t in rows])),
        same_slot=sum(t["same_slot"] for t in rows),
        same_result=sum(t["same_result"] for t in rows),
        same_candidates=sum(t["same_candidates"] for t in rows),
    )


def trial(pipe, row, mode, expected, detector, workers):
    """Second timer includes loading source and geometry and encoding the single winner."""
    start = time.perf_counter()
    src = generate.source(row)
    pixels, _, _, _, meta = pipe.run(src, row["full_index"], mode, detector, workers)
    key = {"standard": "Balanced", "refined": "Refined"}.get(mode, generate.ARMS[mode][0])
    slot = meta["choices"][key]
    Image.fromarray(pixels[slot]).save(io.BytesIO(), "PNG")
    total = time.perf_counter() - start
    # Archived PNGs are read only after both clocks have stopped.
    generate.bind(meta, row)
    # A correction is a second rendering of one of the original sixteen proxies.
    refs = {
        (r["proxy"], i == 16): load_png(r["png"], r["sha256"])
        for i, r in enumerate(expected["proposals"]) if not (mode == "standard" and i == 16)
    }
    ids = [(r["proxy"], i == 16) for i, r in enumerate(meta["proposals"])]
    chosen = expected["choices"][key]
    winner = (expected["proposals"][chosen]["proxy"], chosen == 16)
    return dict(
        full_index=row["full_index"], ms=meta["seconds"] * 1000, io_ms=total * 1000,
        **{k: meta[k] for k in ("attempted", "adapted", "expanded", "peak_bytes")},
        same_slot=ids[slot] == winner, same_result=np.array_equal(pixels[slot], refs[winner]),
        same_candidates=sum(
            p in refs and np.array_equal(image, refs[p])
            for p, image in zip(ids, pixels, strict=True)
        ),
    )


def run(name, runs):
    _, rows = sources.rows()
    archive = {}
    seals = {}
    models = set()
    for exp in runs:
        plan, items = generate.reopen(exp, rows)
        mode = plan["recipe"]["mode"]
        if plan["n"] != 384 or mode in archive:
            raise ValueError("Require distinct locked dev budgets")
        archive[mode] = items
        models.add(plan["recipe"]["model"])
        seals[exp] = digest(c.BASE / exp / "frozen.json")
    if len(models) != 1:
        raise ValueError("Different adapters")
    if "refined" in archive:
        if "standard" in archive:
            raise ValueError("Duplicate standard budget")
        # Re-run the baseline separately, without the extra decode or its buffers.
        archive["standard"] = archive["refined"]
    dest = c.local(c.BASE / name)
    dest.mkdir(exist_ok=False)
    pipe = pipeline.Pipeline(
        models.pop(), learned="scout" in archive, refined="refined" in archive
    )
    control = next(i for i in range(384) if i not in direct.RANDOM)
    records = {k: [] for k in archive}
    budgets = list(archive)
    with MediaPipeFaceLandmarker(DETECTOR) as detector, ThreadPoolExecutor(max_workers=4) as pool:
        for j, i in enumerate([control, *direct.RANDOM]):
            k = j % len(budgets)
            for mode in budgets[k:] + budgets[:k]:
                out = trial(pipe, rows[i], mode, archive[mode][i], detector, pool)
                if j:
                    records[mode].append(out)
            if not j % 8:
                print(j, "after warm-up")
    summary = {mode: stats(r) for mode, r in records.items()}
    write(dest / "latency.json", dict(
        source=seals, code=digest(__file__), control=control, indices=direct.RANDOM,
        gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), summary=summary,
        rows=records,
    ))
    print(summary, digest(dest / "latency.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", type=c.name)
    parser.add_argument("runs", type=c.name, nargs="+")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    args = parser.parse_args()
    run(args.name, args.runs)
