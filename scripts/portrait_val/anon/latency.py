"""Warm model latency at one, four and sixteen proxies. No new outputs for scoring.

Four-way metrics use an exact prefix of the original sixteen-way PNGs. Timing a
standalone four-way job instead changes CUDA batch shapes, so also audit the
pixel and ranking differences and never publish the rerenders as predictions.
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

from . import contract as c

if __name__ == "__main__":
    c.protect()

import cv2
import numpy as np
import torch

from facial_recog.preprocessing.face_geometry import MediaPipeFaceLandmarker

from .. import direct384 as direct
from ..protocol import digest, load_png, write
from ..subset384 import DETECTOR
from . import cache, fusion, motion, partners, plus, propose, render

BUDGETS = (1, 4, 16)


def minimum(costs):
    if len(costs) not in BUDGETS or not np.isfinite(costs).all():
        raise ValueError("Invalid profiling budget or score")
    return int(np.argmin(costs))


@torch.no_grad()
def run(pipe, src, row, detector, workers, n):
    if n == partners.SIZE:
        images, _, _, info = pipe.run(src, row, detector, workers)
        return images, info["choice"]["slot"], info["seconds"], info["peak_bytes"]
    if n not in (1, 4):
        raise ValueError("Expected a single batch of one or four")
    # Keep the same control, source feedback, rounding and outside-pixel check
    # as Pipeline.run. A single proxy needs no ranking network forward pass.
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    crop, face = motion.source_crop(pipe.engine.lp, src["src"], src["points"])
    driver = pipe.engine.drive(fusion.pixels(torch.from_numpy(face[None]).cuda()))
    np.testing.assert_array_equal(crop, row["crop"])
    np.testing.assert_array_equal(driver["exp"].cpu().numpy().ravel(), row["target"])
    batch = cache.stack([src], ("src", "box", "quad", "theta"))
    driver.update(pipe.teacher(fusion.pixels(batch["src"]), batch, identity=False))
    slots = partners.partners(row["full_index"])[:n]
    images, first, alpha, trace, donors = pipe.candidates(
        src, driver, crop, slots, detector, workers
    )
    keep = alpha == 0
    for x in [first, *images]:
        if not np.array_equal(x[keep], src["src"][keep]):
            raise ValueError("Pixel drift outside the active area")
    choice = 0
    if n > 1:
        partners.assess(list(images), list(donors), trace, src, pipe, detector, workers)
        choice = minimum([item["cost"]["total"] for item in trace])
    torch.cuda.synchronize()
    return images, choice, time.perf_counter() - start, torch.cuda.max_memory_allocated()


def compare(outputs, slot, refs, expected):
    if len(refs) != len(outputs) or not 0 <= slot < len(refs) or not 0 <= expected < len(refs):
        raise ValueError("Wrong number of profiling outputs")
    differences = np.abs(np.asarray(outputs, float) - np.asarray(refs, float))
    return dict(
        same_slot=slot == expected,
        same_candidates=int((differences.max(axis=(1, 2, 3)) == 0).sum()),
        mean_abs=float(differences.mean()),
        same_result=bool(np.array_equal(outputs[slot], refs[expected])),
    )


def summarize(rows):
    times = np.asarray([r["ms"] for r in rows])
    return dict(
        n=len(rows),
        mean_ms=float(times.mean()),
        median_ms=float(np.median(times)),
        p95_ms=float(np.percentile(times, 95)),
        peak_mib=max(r["peak_bytes"] for r in rows) / 2**20,
        same_slot=sum(r["same_slot"] for r in rows),
        same_result=sum(r["same_result"] for r in rows),
        same_candidates=sum(r["same_candidates"] for r in rows),
        mean_abs=float(np.mean([r["mean_abs"] for r in rows])),
    )


def measure(key):
    root = c.local(c.BASE / key)
    dest = root / "latency.json"
    if dest.exists():
        raise FileExistsError(dest)
    _, _, rows = direct.inputs()
    plan, archive = c.sealed(key, rows)
    spec = plan["recipe"]
    args = argparse.Namespace(model=spec["model"], votes=spec["auxiliary"])
    if plan["arms"] != plus.DEV or spec != plus.recipe(args):
        raise ValueError("Different D+ recipe")
    pipe = propose.Pipeline(args.model, args.votes)
    control = next(i for i in range(len(rows)) if i not in direct.RANDOM)
    stats = {n: [] for n in BUDGETS}
    with MediaPipeFaceLandmarker(DETECTOR) as detector, ThreadPoolExecutor(max_workers=4) as jobs:
        for j, i in enumerate([control, *direct.RANDOM]):
            row, old = rows[i], archive[i]
            sample = render.source(row)
            entries = old["proposals"]
            if partners.choose(entries, row["full_index"]) != old["choice"]:
                raise ValueError("Expected sealed historical candidates")
            refs = [load_png(x["png"], x["sha256"]) for x in entries]
            start = j % len(BUDGETS)
            for n in BUDGETS[start:] + BUDGETS[:start]:
                out, slot, duration, peak = run(pipe, sample, row, detector, jobs, n)
                expected = minimum([r["cost"]["total"] for r in entries[:n]])
                comparison = compare(out, slot, refs[:n], expected)
                if j:
                    stats[n].append(dict(ms=1000 * duration, peak_bytes=peak, **comparison))
            if j % 8 == 0:
                print("Profiled", j, "after warm-up", flush=True)
    final = {n: summarize(stat) for n, stat in stats.items()}
    write(
        dest,
        dict(
            frozen=digest(root / "frozen.json"),
            code=digest(__file__),
            warmup=control,
            indices=direct.RANDOM,
            summary=final,
            rows=stats,
        ),
    )
    print(final, digest(dest), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=c.name)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    measure(parser.parse_args().run)
