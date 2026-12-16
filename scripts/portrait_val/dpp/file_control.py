"""Raw-file stopwatch for D+ and individually rendered fixed-budget paths."""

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
from ..anon import plus, propose
from ..protocol import FIXED, PINS, check, digest, load_png, read, write
from ..subset384 import DETECTOR
from . import file_latency, generate, latency, pipeline, sources

STANDARD = ("Legacy", "Balanced", "Expression", "Private")


def sample(rows, use_val, smoke):
    if smoke:
        return [generate.SMOKE[0], 384] if use_val else generate.SMOKE[:2]
    return file_latency.indices("val" if use_val else "dev", rows)


def render_mode(arm):
    if arm in STANDARD:
        return "standard"
    if arm == "Refined":
        return "refined"
    raise ValueError("Expected an independently selectable fixed-budget arm")


def standard(archive):
    """The 16-way comparison is an actual render with no eye retry."""
    count = len(archive["proposals"])
    if count not in (16, 17) or count != archive["adapted"] or archive["attempted"] != 16:
        raise ValueError("Unexpected control length")
    slots = {k: v for k, v in archive["choices"].items() if k != "Refined"}
    if any(not 0 <= i < 16 for i in slots.values()) or "Balanced" not in slots:
        raise ValueError("Bad standard selection")
    return dict(archive, choices=slots, adapted=16, proposals=archive["proposals"][:16])


def verify_old(data, expected, file):
    images, _, mask, meta = data
    if len(images) != 16 or meta["choice"] != expected["choice"]:
        raise ValueError("Changed historical decision")
    check(expected["mask"]["png"], expected["mask"]["sha256"])
    with Image.open(expected["mask"]["png"]) as im:
        np.testing.assert_array_equal(mask, np.asarray(im))
    pairs = zip(images, meta["proposals"], expected["proposals"], strict=True)
    for y, actual, ref in pairs:
        if any(actual[k] != ref[k] for k in ("proxy", "matrix", "cost")):
            raise ValueError("Changed historical transform or cost")
        np.testing.assert_array_equal(y, load_png(ref["png"], ref["sha256"]))
    with Image.open(file) as im:
        np.testing.assert_array_equal(np.asarray(im), images[expected["choice"]["slot"]])
    return dict(same_candidates=16, same_slot=True, same_result=True, png=digest(file))


def trial(pipe, original, index, mode, detector, pool, file):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    src = file_latency.raw_source(original, detector)
    decoded = time.perf_counter()
    if mode == "Dplus":
        data = pipe.run(src, {"full_index": index}, detector, pool)
        slot = data[-1]["choice"]["slot"]
    else:
        kind = render_mode(mode)
        data = pipe.run(src, index, kind, detector, pool)
        slot = data[-1]["choices"][mode]
    with file.open("xb") as f:
        Image.fromarray(data[0][slot]).save(f, "PNG")
        f.flush()
        os.fsync(f.fileno())
    torch.cuda.synchronize()
    end = time.perf_counter()
    info = dict(
        ms=1000 * data[-1]["seconds"], io_ms=1000 * (end - start),
        source_ms=1000 * (decoded - start), peak_bytes=torch.cuda.max_memory_allocated(),
        reserved_bytes=torch.cuda.max_memory_reserved(), attempted=16, expanded=False,
        adapted=len(data[0]),
    )
    return src, data, info


def budgets(stage, plan):
    ablation = stage == "ablation"
    recipe = plan["recipe"]
    expected = ("dpp_fixed", "standard") if ablation else ("dpp_main", "refined")
    if (plan["n"] != 384 or (recipe["model"], recipe["mode"]) != expected
            or plan["prior"] is not None):
        raise ValueError("Wrong D++ control")
    if ablation:
        return {"Fixed" + k: k for k in STANDARD}
    if stage == "fixed":
        return {k: k for k in ("Balanced", "Refined")}
    if stage == "additional":
        return {k: k for k in STANDARD if k != "Balanced"}
    raise ValueError("Unexpected fixed-budget stage")


def run(args):
    check(DETECTOR, FIXED[Path(DETECTOR)])
    _, rows = sources.rows()
    old = args.stage == "baseline"
    if args.val and not old:
        raise ValueError("Full-Val timing sample needs both source archives")
    name = "dp_clean" if old else args.parent
    seal = digest(c.BASE / name / "frozen.json")
    if old:
        spec = read(c.BASE / name / "plan.json")["recipe"]
        cfg = argparse.Namespace(model=spec["model"], votes=spec["auxiliary"])
        if seal != sources.ARCHIVES[name] or plus.recipe(cfg) != spec:
            raise ValueError("Wrong D+ control")
        if args.val:
            more = read(c.BASE / "val_clean" / "plan.json")
            if more["prior"] != seal or more["recipe"] != spec or more["n"] != 2220:
                raise ValueError("Different D+ recipe or held-out parent")
        references = rows if args.val else rows[:384]
        policies = {"Dplus": "Dplus"}
    else:
        plan, references = generate.reopen(name, rows)
        policies = budgets(args.stage, plan)
    arms = list(policies)
    dest = c.local(c.BASE / args.name)
    folder = c.local(c.IMAGES / args.name)
    dest.mkdir(exist_ok=False)
    folder.mkdir(exist_ok=False)
    indices = sample(rows, args.val, args.smoke)
    control = next(i for i in range(384) if i not in direct.RANDOM + generate.SMOKE + indices)
    write(dest / "plan.json", dict(
        code=digest(__file__), raw=digest(file_latency.__file__), archive=seal,
        parent=name, control=control, indices=indices, arms=arms, smoke=args.smoke,
        sources=sources.ARCHIVES if args.val else {name: seal},
    ))
    start = time.perf_counter()
    pipe = (propose.Pipeline(cfg.model, cfg.votes) if old else pipeline.Pipeline(
        plan["recipe"]["model"], refined=plan["recipe"]["mode"] == "refined",
    ))
    init = time.perf_counter() - start
    records = {k: [] for k in arms}
    with MediaPipeFaceLandmarker(DETECTOR) as detector, ThreadPoolExecutor(max_workers=4) as pool:
        for j, i in enumerate([control, *indices]):
            shift = j % len(arms)
            row, expected = rows[i], references[i]
            path = Path(PINS["root"]) / row["input"]
            for arm in arms[shift:] + arms[:shift]:
                mode = policies[arm]
                file = folder / f"{j:03}_{arm}.png"
                src, data, out = trial(pipe, path, row["full_index"], mode, detector, pool, file)
                if old:
                    cached = generate.source(row)
                    for key, value in cached.items():
                        np.testing.assert_array_equal(src[key], value)
                    out.update(verify_old(data, expected, file))
                else:
                    generate.bind(data[-1], row)
                    ref = standard(expected) if mode in STANDARD else expected
                    out.update(file_latency.compare(src, row, data, ref, mode, file))
                if j:
                    records[arm].append(out)
                del src, data
            if not j:
                warm = time.perf_counter() - start - init
            if not j % 8:
                print("Verified", j, "after warm-up")
    summary = {
        k: dict(
            **latency.stats(items), source_ms=float(np.mean([t["source_ms"] for t in items])),
            reserved_mib=max(t["reserved_bytes"] for t in items) / 2**20,
        ) for k, items in records.items()
    }
    check(c.BASE / name / "frozen.json", seal)
    if args.val:
        check(c.BASE / "val_clean" / "frozen.json", sources.ARCHIVES["val_clean"])
    write(dest / "latency.json", dict(
        plan=digest(dest / "plan.json"), load_s=init, warmup_s=warm, summary=summary,
        rows=records, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
    ))
    print(summary, digest(dest / "latency.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["baseline", "fixed", "additional", "ablation"])
    ap.add_argument("name", type=c.name)
    ap.add_argument("--parent", type=c.name, default="dpp_std_dev")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--val", action="store_true", help="Time D+ on the 128-source Val sample")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    run(ap.parse_args())
