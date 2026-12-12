"""Isolated fixed-person interventions. No inference from formal evaluators."""

import argparse
import csv
import io
import json
import time
from pathlib import Path

from .motion_guard import isolate_motion

if __name__ == "__main__":
    isolate_motion()

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from facial_recog.core.config import load_runtime_config
from facial_recog.datasets.manifest import read_manifest
from facial_recog.models.anonymizer.au import AU_ORDER
from facial_recog.preprocessing.au import libreface_alignment_quad
from facial_recog.preprocessing.face_geometry import (
    MediaPipeFaceLandmarker,
    load_geometry,
    source_image_to_canvas,
    source_to_canvas_points,
)

from . import motion_rules as rules
from .adapter import LivePortrait, motion_mask, place, warp
from .adaptive import POOL_SHA, SELECTION
from .generate import CACHE, proxy_cache
from .protocol import BANK, FIXED, GEOM, LOCK, PINS, ROOT, check, digest, load_png, read, write
from .selector import Selector, pixels
from .subset384 import CACHE_SHA, CAND, DETECTOR, metadata, source, verify

REPORT = ROOT / "portrait_val384_motion"
NEW = Path("outputs/val/anonymized/portrait_val384_motion")
TRAIN = REPORT / "train.npz"
PLAN = REPORT / "plan.json"
MASK = motion_mask().numpy()
TEN = np.linspace(0, 383, 10, dtype=int).tolist()
WORKERS = 4
CONFIG = dict(
    split="val",
    n=384,
    ten=TEN,
    batch=1,
    workers=WORKERS,
    au=list(rules.DIRECTIONS),
    ridge=rules.RIDGE,
    gain=rules.GAIN,
    clip=rules.LIMIT,
    eps=rules.EPS,
    ranks=[5, 3],
    low=64,
    mask=np.flatnonzero(MASK).tolist(),
    max_renders=14,
    protocol="8b2caa324226ef6b81390e65007a5d147f77fc89632163635fbb5601f46d0d95",
)


def fingerprint():
    folder = Path(__file__).parent
    files = [
        folder / n
        for n in (
            "motion_rules.py",
            "motion_guard.py",
            "motion384.py",
            "run_motion384.sh",
            "subset384.py",
            "adaptive.py",
        )
    ]
    files.extend(
        [
            LOCK,
            Path("configs/data.yaml"),
            Path("configs/anonymizer/cgan_alpha_v6_contour_decay.yaml"),
        ]
    )
    return {p.name: digest(p) for p in files}


def au_raw(sel, img, quad):
    return rules.array(sel.au(pixels([img]), quad)[0].cpu().numpy(), (12,))


def calibrate(lp, sel, cache):
    cfg = load_runtime_config("configs/data.yaml", "data")["celebahq"]
    check(cfg["manifest"], "417b0c991c8a320c4d5cc1975c191f9ceb1be0f068a5f532685263d56d88b81e")
    train = {r.path for r in read_manifest(cfg["manifest"], "train")}
    pairs = [r for r in cache["pairs"] if "failure" not in r]
    if len(pairs) != 512 or len({r["path"] for r in pairs} & train) != 512:
        raise ValueError("Changed reference split")
    au, motion = [], []
    for r in pairs:
        path = Path(r["path"])
        src = Path(cfg["root"]) / path
        gp = Path("data/processed/celebahq/geometry") / path.with_suffix(".npz")
        check(src, r["source"])
        check(gp, r["geometry"])
        g = load_geometry(gp)
        x = source_image_to_canvas(Image.open(src).convert("RGB"), g)
        pts = source_to_canvas_points(g.landmarks[:, :2], g)
        quad = torch.from_numpy(libreface_alignment_quad(pts)[None]).cuda()
        au.append(au_raw(sel, x, quad))
        motion.append(lp.encode(x, lp.crop(pts)[0])["exp"][0].cpu().numpy()[MASK])
    b = sel.bound.cpu().numpy()[MASK]
    np.testing.assert_allclose(np.std(motion, axis=0) / 2, b, rtol=1e-5, atol=1e-8)
    pars = rules.fit(au, motion, b, AU_ORDER)
    with TRAIN.open("xb") as f:
        np.savez_compressed(f, **pars, au=au, motion=motion, paths=[r["path"] for r in pairs])
    print("Calibrated", len(au), pars["directions"], flush=True)


def pool():
    check(SELECTION, POOL_SHA)
    doc = read(SELECTION)
    if (
        doc["split"] != "val"
        or doc["canvas_size"] != [256, 256]
        or doc["coordinate_space"] != "geometry_canvas"
        or len(doc["items"]) != 384
    ):
        raise ValueError("Unexpected pool")
    return doc["items"]


def checked_source(row):
    x, points, five, box, signature = source(row["input"])
    if signature != row["source_geometry_digest"] or list(box) != row["box"]:
        raise ValueError("Source/geometry/box changed")
    np.testing.assert_array_equal(row["five"], five)
    return x, points, five, box


def prepare(rows, lp, sel, cache):
    start = time.time()
    REPORT.mkdir(parents=True, exist_ok=False)
    NEW.mkdir(parents=True, exist_ok=False)
    calibrate(lp, sel, cache)
    manifest = Path(PINS["manifest"])
    check(manifest, FIXED[manifest])
    with manifest.open() as f:
        paths = [
            r["path"]
            for r in csv.DictReader(f)
            if r["split"] == "val" and (GEOM / Path(r["path"]).with_suffix(".npz")).is_file()
        ]
    bank = read(BANK / "manifest.json")["items"]
    ids = [r["full_index"] for r in rows]
    if len(paths) != 2604 or ids != sorted(set(ids)):
        raise ValueError("Pins Val order changed")
    choices = []
    for i, row in zip(ids, rows, strict=True):
        verify(row, i, paths[i])
        checked_source(row)
        for c in row["candidates"]:
            if c["corrected"] or c["proxy_seed"] != bank[c["proxy"]]["seed"]:
                raise ValueError("Changed proxy")
            if c["valid"] and bool((np.asarray(c["cosine"]) < sel.thresholds).all()) != c["passed"]:
                raise ValueError("Changed screen")
        pick = rules.choose_a(row["candidates"])
        if pick["slot"] is None:
            write(
                REPORT / "failure.json", dict(input=row["input"], reason=pick, attempts=len(rows))
            )
            raise ValueError("No baseline; cannot score full sample")
        choices.append(pick)
    write(
        PLAN,
        dict(
            config=CONFIG,
            code=fingerprint(),
            pool=POOL_SHA,
            cache=CACHE_SHA,
            train=digest(TRAIN),
            choices=choices,
            seconds=time.time() - start,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        ),
    )


def load_plan(rows):
    plan = read(PLAN)
    check(TRAIN, plan["train"])
    if (
        plan["config"] != CONFIG
        or plan["code"] != fingerprint()
        or plan["pool"] != POOL_SHA
        or plan["cache"] != CACHE_SHA
        or plan["choices"] != [rules.choose_a(r["candidates"]) for r in rows]
    ):
        raise ValueError("Plan or baseline changed")
    with np.load(TRAIN) as f:
        return dict(f)


def decide(base, record):
    record["reason"] = rules.verdict(base, record)
    record["accepted"] = record["reason"] == "accepted"
    record["final_sha256"] = (record if record["accepted"] else base)["sha256"]


def process(row, base, proxy, lp, sel, pars, smoke):
    start = time.perf_counter()
    i = row["full_index"]
    x, pts, five, box = checked_source(row)
    crop = np.array(row["crop"])
    np.testing.assert_array_equal(lp.crop(pts)[0], crop)
    driver = lp.encode(x, crop)
    a = load_png(CAND / base["png"], base["sha256"])
    initial = np.asarray(base["expression"], np.float32).reshape(21, 3)
    ep = proxy["motion"]["exp"][0].cpu().numpy()
    np.testing.assert_array_equal(initial, np.where(MASK, driver["exp"][0].cpu().numpy(), ep))
    mapping = rules.array(base["mapping"], (2, 3))
    result = dict(
        input=row["input"],
        full_index=i,
        source_geometry_digest=row["source_geometry_digest"],
        proxy=base["proxy"],
        slot=base["slot"],
        mapping=base["mapping"],
        A=base["sha256"],
        renders=0,
        replay=False,
    )
    b = pars["b"]

    def render(exp):
        tensor = torch.from_numpy(exp[None]).cuda()
        raw = lp.render(proxy["motion"], driver, tensor)
        high = place(raw, proxy["inverse"], proxy["rgb"])
        return warp(high, mapping, 256, cv2.BORDER_REPLICATE)

    if smoke:
        y = render(initial)
        np.testing.assert_array_equal(y, a)
        stream = io.BytesIO()
        Image.fromarray(y).save(stream, format="PNG")
        if stream.getvalue() != (CAND / base["png"]).read_bytes():
            raise ValueError("A PNG replay drift")
        result["replay"] = True
    ref = sel.measure(x, five, box, pts)
    quad = torch.from_numpy(libreface_alignment_quad(pts)[None]).cuda()

    def features(img):
        return rules.standardize(au_raw(sel, img, quad), pars["mean"], pars["std"])

    src = rules.standardize(ref[2], pars["mean"], pars["std"])
    f0 = features(a)
    result.update(f_source=src.tolist(), f_base=f0.tolist())
    if smoke:
        score = sel.score(ref, sel.measure(a, five, box, pts))
        np.testing.assert_allclose(score["errors"], base["errors"], atol=1e-6)
        if score["passed"] != base["passed"]:
            raise ValueError("Replayed screen differs")

    def trial(step):
        exp = rules.apply_step(initial, MASK, step, b)
        if result["renders"] >= 14:
            raise RuntimeError("Exceeded per-source render budget")
        result["renders"] += 1
        return render(exp)

    folder = NEW / str(i)
    folder.mkdir(exist_ok=False)

    def finish(key, step):
        exp = rules.apply_step(initial, MASK, step, b)
        r = dict(valid=False, step=step.tolist(), expression=exp.ravel().tolist())
        if np.array_equal(initial, exp):
            r["failure"] = (
                "no_directions" if key == "C" and not result["probe"]["keep"] else "zero_step"
            )
        else:
            try:
                img = trial(step)
                file = folder / f"{key}.png"
                with file.open("xb") as f:
                    Image.fromarray(img).save(f, format="PNG")
                r.update(png=str(file.relative_to(NEW)), sha256=digest(file))
                y = load_png(file, r["sha256"])
                r.update(sel.score(ref, sel.measure(y, five, box, pts)))
            except ValueError as exc:
                r["failure"] = str(exc)
        decide(base, r)
        result[key] = r

    finish("B", rules.baseline_step(ep[MASK], pars["mu"], b))
    step, result["probe"] = rules.probe_step(
        pars["D"], b, lambda delta: features(trial(delta)), src, f0
    )
    finish("C", step)
    torch.cuda.synchronize()
    result["seconds"] = time.perf_counter() - start
    return result


def positions(stage):
    return TEN if stage == "ten" else [i for i in range(384) if i not in TEN][int(stage) :: WORKERS]


def worker(stage, rows, lp, sel, det, start):
    pars = load_plan(rows)
    if stage != "ten":
        check_ten()
    proxies = proxy_cache(lp, det, False)
    choices = read(PLAN)["choices"]
    path = REPORT / f"{stage}.jsonl"
    with path.open("x") as log:
        for j in positions(stage):
            row = rows[j]
            a = row["candidates"][choices[j]["slot"]]
            try:
                result = process(row, a, proxies[a["proxy"]], lp, sel, pars, stage == "ten")
            except Exception as exc:
                print(json.dumps(dict(input=row["input"], fatal=str(exc))), file=log)
                raise
            print(json.dumps(result, allow_nan=False), file=log, flush=True)
            print(j, result["B"]["reason"], result["C"]["reason"], result["renders"], flush=True)
    write(
        REPORT / f"{stage}.json",
        dict(
            start=start,
            end=time.time(),
            plan=digest(PLAN),
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            log=digest(path),
        ),
    )


def selected_png(base, record, key, raw=False):
    if key != "A":
        c = record[key]
        if c["accepted"] or (raw and "png" in c):
            return load_png(NEW / c["png"], c["sha256"])
    return load_png(CAND / base["png"], base["sha256"])


def panel(rows, records, raw):
    tile = 180
    sheet = Image.new("RGB", (4 * tile, 10 * tile + 22), "white")
    draw = ImageDraw.Draw(sheet)
    for j, label in enumerate(["Source", "A", "B raw" if raw else "B", "C raw" if raw else "C"]):
        draw.text((j * tile + 4, 4), label, fill="black")
    for k, i in enumerate(TEN):
        r = records[i]
        base = rows[i]["candidates"][r["slot"]]
        images = [source(r["input"])[0], *[selected_png(base, r, key, raw) for key in "ABC"]]
        for j, image in enumerate(images):
            sheet.paste(
                Image.fromarray(image).resize((tile, tile), Image.Resampling.LANCZOS),
                (j * tile, k * tile + 22),
            )
    with (REPORT / ("raw10.png" if raw else "comparison.png")).open("xb") as f:
        sheet.save(f, format="PNG")


def validate(row, r, pars):
    slot = rules.choose_a(row["candidates"])["slot"]
    a = row["candidates"][slot]
    if (
        r["input"] != row["input"]
        or r["full_index"] != row["full_index"]
        or r["source_geometry_digest"] != row["source_geometry_digest"]
        or r["slot"] != slot
        or r["A"] != a["sha256"]
        or r["mapping"] != a["mapping"]
        or r["proxy"] != a["proxy"]
        or not 0 <= r["renders"] <= 14
    ):
        raise ValueError("Invalid baseline alignment or render count")
    p = r["probe"]
    keep = p["keep"]
    if sorted(keep + [f["index"] for f in p["failures"]]) != list(range(len(pars["D"]))):
        raise ValueError("Probe accounting")
    k = len(keep)
    step = rules.response_step(
        pars["D"][keep],
        pars["b"],
        np.array(p["plus"]).reshape(k, 12),
        np.array(p["minus"]).reshape(k, 12),
        r["f_source"],
        r["f_base"],
    )
    np.testing.assert_allclose(step, r["C"]["step"], rtol=1e-10, atol=1e-14)
    for key in "BC":
        item = r[key].copy()
        initial = np.array(a["expression"], np.float32).reshape(21, 3)
        exp = rules.apply_step(initial, MASK, item["step"], pars["b"])
        np.testing.assert_array_equal(exp.ravel(), item["expression"])
        if "png" in item:
            if item["png"] != str(Path(str(r["full_index"])) / f"{key}.png"):
                raise ValueError("Wrong raw path")
            load_png(NEW / item["png"], item["sha256"])
        elif item["valid"]:
            raise ValueError("Missing PNG")
        decide(a, item)
        if item != r[key]:
            raise ValueError("Invalid fallback decision")


def check_ten():
    proof = read(REPORT / "check10.json")
    for f, h in proof.items():
        check(REPORT / f, h)


def merge(rows, ten):
    pars = load_plan(rows)
    rec, workers = {}, []
    if not ten:
        check_ten()
    for stage in ["ten"] if ten else ["ten", *map(str, range(WORKERS))]:
        info = read(REPORT / f"{stage}.json")
        check(PLAN, info["plan"])
        path = REPORT / f"{stage}.jsonl"
        check(path, info["log"])
        workers.append(info)
        for j, line in zip(positions(stage), path.read_text().splitlines(), strict=True):
            r = json.loads(line)
            validate(rows[j], r, pars)
            if (j in TEN) != r["replay"]:
                raise ValueError("Missing replay")
            rec[j] = r
    if ten:
        panel(rows, rec, True)
        panel(rows, rec, False)
        files = ["plan.json", "ten.json", "ten.jsonl", "raw10.png", "comparison.png"]
        write(REPORT / "check10.json", {name: digest(REPORT / name) for name in files})
        return
    items = [rec[i] for i in range(384)]
    write(
        REPORT / "selection.json", dict(split="val", arms=list("ABC"), workers=workers, items=items)
    )
    files = ["selection.json", "plan.json", "check10.json", "train.npz"]
    write(REPORT / "frozen.json", {name: digest(REPORT / name) for name in files})
    print("Sealed", len(items), "renders", sum(r["renders"] for r in items))


@torch.inference_mode()
def main(stage):
    start = time.time()
    rows = pool()
    if stage == "freeze":
        merge(rows, False)
        return
    cache = metadata()
    check(DETECTOR, FIXED[Path(DETECTOR)])
    with MediaPipeFaceLandmarker(DETECTOR) as det:
        lp = LivePortrait()
        sel = Selector(det)
        if sel.au.metadata != cache["au"]:
            raise ValueError("AU teacher changed")
        sel.restore(CACHE / "calibration.npz", cache["sha256"])
        torch.cuda.reset_peak_memory_stats()
        if stage == "prepare":
            prepare(rows, lp, sel, cache)
        else:
            worker(stage, rows, lp, sel, det, start)
    if stage == "ten":
        merge(rows, True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "ten", "freeze", *map(str, range(WORKERS))])
    cv2.setNumThreads(0)
    torch.set_num_threads(2)
    main(ap.parse_args().stage)
