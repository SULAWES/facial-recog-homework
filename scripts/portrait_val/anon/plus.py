"""Generate, resume and seal D+ without access to any official model or score."""

import argparse
import fcntl
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import contract as c

if __name__ == "__main__":
    c.protect()

import cv2
import numpy as np
import torch
from PIL import Image

from facial_recog.preprocessing.face_geometry import MediaPipeFaceLandmarker

from .. import direct384 as direct
from ..adapter import LivePortrait
from ..direct_composite import SHA, FaceParser
from ..protocol import FIXED, LOCK, check, digest, load_png, read, write
from ..subset384 import CACHE_SHA, DETECTOR, SUBSET_SHA, source
from . import (
    auxiliary,
    bplus,
    cache,
    fusion,
    motion,
    partners,
    propose,
    render,
    rim,
    teachers,
    votes,
)

DEV = ["Dfit", "Dplus"]
REMAINING = ["First0", "First", "Dplus"]


def remaining_rows(full, subset):
    used = set(subset)
    if len(full) != 2604 or len(used) != 384 or not used <= set(range(len(full))):
        raise ValueError("Historical cohort changed")
    rows = [dict(input=r.path, full_index=i) for i, r in enumerate(full) if i not in used]
    if len(rows) != 2220 or len({r.path for r in full}) != 2604:
        raise ValueError("Incorrect Val complement")
    return rows


def materialize(row):
    if "A" in row:
        return row
    _, _, five, box, signature = source(row["input"])
    return dict(**row, five=five.tolist(), box=list(box), source_geometry_digest=signature)


def recipe(args):
    files = [__file__, LivePortrait.__module__, FaceParser.__module__]
    files = [files[0], *(Path(x.replace(".", "/") + ".py") for x in files[1:])]
    files += [
        z.__file__
        for z in (propose, partners, rim, render, fusion, motion, cache, teachers, auxiliary, votes)
    ]
    check(DETECTOR, FIXED[Path(DETECTOR)])
    return dict(
        model=args.model,
        training=digest(c.local(c.CKPT / args.model / "complete.json")),
        best=digest(c.local(c.CKPT / args.model / "best.pt")),
        auxiliary=args.votes,
        export=digest(c.local(c.CKPT / args.votes / "votes.json")),
        source=votes.HASH,
        assets=digest(LOCK),
        parser=SHA,
        bank=CACHE_SHA,
        batch=propose.BATCH,
        count=partners.SIZE,
        subset=SUBSET_SHA,
        code={Path(p).name: digest(p) for p in files},
    )


def plan_for(args, rows):
    binding = recipe(args)
    if args.prior:
        parent = c.local(c.BASE / args.prior)
        old = read(parent / "frozen.json")
        check(parent / "plan.json", old["plan.json"])
        prior = read(parent / "plan.json")
        if prior["arms"] != DEV or prior["recipe"] != binding or prior["n"] != 384:
            raise ValueError("Changed recipe on remaining Val")
        parent_sha = digest(parent / "frozen.json")
    else:
        parent_sha = None
    return dict(
        arms=REMAINING if args.prior else DEV,
        split="val",
        prior=parent_sha,
        recipe=binding,
        smoke=list(range(6)) if args.prior else bplus.SMOKE,
        n=len(rows),
        order=[[t["input"], t["full_index"]] for t in rows],
    )


def save_row(parent, i, row, sha, data, workers):
    images, first, alpha, meta = data
    folder = c.local(parent / f"{i:04}")
    if folder.exists():
        raise FileExistsError(folder)
    # Publish the entire row atomically so interrupted saves cannot be used as candidates.
    tmp = Path(tempfile.mkdtemp(dir=parent, prefix=f".{i:04}_"))

    def save(file, rgb):
        record = direct.save(tmp / file, Image.fromarray(rgb))
        record["png"] = str(folder / file)
        return record

    result = dict(
        index=i,
        input=row["input"],
        full_index=row["full_index"],
        five=row["five"],
        box=row["box"],
        source_geometry_digest=row["source_geometry_digest"],
        plan=sha,
        mask=save("support.png", alpha),
        **meta,
    )
    jobs = [workers.submit(save, f"{j:02}.png", im) for j, im in enumerate(images)]
    for entry, job in zip(result["proposals"], jobs, strict=True):
        entry.update(job.result())

    def arm(slot, ranked):
        f = result["proposals"][slot]
        return dict(
            png=f["png"],
            sha256=f["sha256"],
            seconds=meta["seconds" if ranked else "render_seconds"],
            peak_bytes=meta["peak_bytes" if ranked else "render_peak"],
        )

    result["Dplus"] = arm(meta["choice"]["slot"], True)
    if "A" in row:
        result["A"] = row["A"]
        result["Dfit"] = arm(row["A"]["slot"], False)
    else:
        result["First"] = arm(0, False)
        result["First0"] = dict(result["First"])
        result["First0"].update(save("disabled.png", first))
    write(tmp / "trace.json", result)
    tmp.rename(folder)
    return result


def verify_row(folder, row, i, sha):
    t = read(folder / "trace.json")
    if (
        t["index"] != i
        or t["plan"] != sha
        or any(
            t[k] != row[k] for k in ("input", "full_index", "source_geometry_digest", "five", "box")
        )
    ):
        raise ValueError("Source or plan drift")
    index = row["full_index"]
    if t["choice"] != partners.choose(t["proposals"], index):
        raise ValueError("Independent selection drift")
    expected = {"Dplus": t["choice"]["slot"]}
    if "A" in row:
        if t["A"] != row["A"]:
            raise ValueError("Wrong historical proxy")
        expected["Dfit"] = row["A"]["slot"]
        if t["proposals"][expected["Dfit"]]["proxy"] != row["A"]["proxy"]:
            raise ValueError("Wrong control assignment")
    else:
        expected["First"] = 0
    for key, slot in expected.items():
        if any(t[key][k] != t["proposals"][slot][k] for k in ("png", "sha256")):
            raise ValueError("Output outside the declared slot")
    mask = t["mask"]
    check(mask["png"], mask["sha256"])
    with Image.open(mask["png"]) as image:
        alpha = np.array(image)
    if alpha.shape != (256, 256) or alpha.dtype != np.uint8 or not alpha.any():
        raise ValueError("Invalid D+ support")
    # A digest covers every immutable candidate. Recheck pixels for all released arms.
    for j, entry in enumerate(t["proposals"]):
        if entry["png"] != str(folder / f"{j:02}.png"):
            raise ValueError("Candidate path drift")
        check(entry["png"], entry["sha256"])
    outside = alpha == 0
    source_pixels = direct.canvas(row)[0][outside]
    for arm in DEV if "A" in row else REMAINING:
        out = load_png(t[arm]["png"], t[arm]["sha256"])
        np.testing.assert_array_equal(source_pixels, out[outside])
    return t


def preview(rows, items, root, plan):
    remaining = plan["prior"] is not None
    titles = (
        ["Source", "Disabled", "First", "D+"]
        if remaining
        else ["Source", "Historical A", "D+ same proxy", "D+ selected", "Support"]
    )
    for j in range(0, len(items), 6):
        lines = []
        for t in items[j : j + 6]:
            i = t["index"]
            first = direct.canvas(materialize(rows[i]))[0]
            arms = REMAINING if remaining else ["A", *DEV]
            frames = [first] + [load_png(t[k]["png"], t[k]["sha256"]) for k in arms]
            if not remaining:
                frames.append(np.array(Image.open(t["mask"]["png"])))
            lines.append((i, frames))
        bplus.panel(root / f"inspect_{j:02}.jpg", lines, titles, tile=216)


def run(args):
    full, subset, previous = direct.inputs()
    rows = remaining_rows(full, subset) if args.prior else previous
    plan = plan_for(args, rows)
    root = c.local(c.BASE / args.run)
    out = c.local(c.IMAGES / args.run)
    smoke = args.stage == "smoke"
    if not root.exists() and smoke:
        root.mkdir(parents=True)
        out.mkdir(parents=True, exist_ok=False)
        write(root / "plan.json", plan)
    lock = (root / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
    if (root / "frozen.json").exists() or read(root / "plan.json") != plan:
        raise ValueError("Run already sealed or inputs changed")
    sha = digest(root / "plan.json")
    if smoke:
        if (root / "smoke.json").exists():
            raise FileExistsError("Smoke already complete")
        order = plan["smoke"]
    else:
        first = read(root / "smoke.json")
        if first["plan"] != sha or [r["index"] for r in first["items"]] != plan["smoke"]:
            raise ValueError("Incorrect smoke")
        order = range(len(rows))
    pipe = propose.Pipeline(args.model, args.votes)
    if pipe.audit["sha256"]["best.pt"] != plan["recipe"]["best"]:
        raise ValueError("Model changed")
    print("Verified frozen D. Number of candidates:", partners.SIZE, "plan", sha, flush=True)
    records = []
    tick = time.perf_counter()
    with MediaPipeFaceLandmarker(DETECTOR) as detector, ThreadPoolExecutor(max_workers=4) as pool:
        for j, i in enumerate(order):
            row = materialize(rows[i])
            path = c.local(out / f"{i:04}")
            if not path.exists():
                example = render.source(row if "A" in row else dict(row, A=dict(proxy=0)))
                data = pipe.run(example, row, detector, pool)
                save_row(out, i, row, sha, data, pool)
            t = verify_row(path, row, i, sha)
            records.append(t)
            if smoke or j % 16 == 0:
                print(
                    i,
                    t["choice"],
                    round(t["seconds"], 3),
                    round(t["peak_bytes"] / 2**20),
                    round(time.perf_counter() - tick, 1),
                    flush=True,
                )
    if smoke:
        preview(rows, records, root, plan)
        write(root / "smoke.json", dict(plan=sha, items=records))
        return
    for item in first["items"]:
        if item != records[item["index"]]:
            raise ValueError("Smoke row changed")
    if not args.prior:
        c.check_selection(rows, records, DEV)
    write(root / "selection.json", dict(items=records))
    keys = ("plan.json", "smoke.json", "selection.json")
    write(root / "frozen.json", {k: digest(root / k) for k in keys})
    print("sealed", len(records), digest(root / "frozen.json"), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["smoke", "rest"])
    ap.add_argument("run", type=c.name)
    ap.add_argument("--model", type=c.name, required=True)
    ap.add_argument("--votes", type=c.name, required=True)
    ap.add_argument(
        "--prior",
        type=c.name,
        help="Lock to the exact 384-row D+ plan on the disjoint Val complement",
    )
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    run(ap.parse_args())
