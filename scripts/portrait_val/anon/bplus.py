"""Replay A with two fixed compositors, with an inspection stop before the full run."""

import argparse
import time
from pathlib import Path

from . import contract as c

if __name__ == "__main__":
    c.protect()

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from facial_recog.preprocessing.face_geometry import load_geometry

from .. import direct384 as direct
from ..direct_composite import SHA, FaceParser
from ..protocol import GEOM, check, digest, load_png, read, write
from . import fusion

ARMS = ("B1", "B2")
SMOKE = list(dict.fromkeys(c.CASES + direct.RANDOM))


def plan():
    files = [Path(__file__), Path(fusion.__file__), Path(c.__file__)]
    return dict(
        code={p.name: digest(p) for p in files},
        parser=SHA,
        source=direct.FINAL,
        split="val",
        arms=list(ARMS),
        random32=direct.RANDOM,
        cases=c.CASES,
        smoke=SMOKE,
    )


def panel(path, lines, titles, tile=212):
    sheet = Image.new("RGB", (len(titles) * tile, (tile + 22) * len(lines)), "#151b20")
    pen = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 13)
    for i, (index, images) in enumerate(lines):
        for j, (title, img) in enumerate(zip(titles, images, strict=True)):
            x, y = j * tile, i * (tile + 22)
            pen.text((x + 6, y + 3), f"#{index:03}   {title}", font=font, fill="#97e2d1")
            image = Image.fromarray(img).convert("RGB")
            sheet.paste(image.resize((tile, tile), Image.Resampling.LANCZOS), (x, y + 22))
    with path.open("xb") as f:
        sheet.save(f, "JPEG", quality=94, subsampling=0)


def infer(i, r, parser, root, images):
    x, pts, five = direct.canvas(r)
    a = r["A"]
    y = load_png(a["png"], a["sha256"])
    g = load_geometry(GEOM / Path(r["input"]).with_suffix(".npz"))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    fixed, audit = fusion.prepare(x, y, g.inner_face_mask, pts, five, parser(x, y))
    config = {k: torch.from_numpy(v[None]).cuda() for k, v in fixed.items()}
    donor = fusion.pixels(torch.from_numpy(y[None]).cuda())
    torch.cuda.synchronize()
    setup = time.perf_counter() - start
    alpha = fixed["alpha"]
    rec = dict(
        index=i,
        full_index=r["full_index"],
        input=r["input"],
        A=a,
        audit=audit,
        mask=direct.save(root / "masks" / f"{i:03}.png", Image.fromarray(alpha)),
    )
    for arm in ARMS:
        tick = time.perf_counter()
        rgb = fusion.quantize(fusion.compose(donor, config, arm))[0]
        torch.cuda.synchronize()
        seconds = setup + time.perf_counter() - tick
        if not np.array_equal(x[alpha == 0], rgb[alpha == 0]):
            raise ValueError("Changed outside mask")
        rec[arm] = dict(
            **direct.save(images / arm / f"{i:03}.png", Image.fromarray(rgb)),
            seconds=seconds,
            peak_bytes=torch.cuda.max_memory_allocated(),
            black=int(((rgb.max(2) == 0) & (x.max(2) > 0)).sum()),
        )
    return rec


def preview(rows, items, root):
    check(
        direct.REPORT / "frozen.json",
        "495b0c5ff5db1f1fc9eade7c0bb821197a14e66aae17d98c7799d0fe907734da",
    )
    check(direct.REPORT / "selection.json", read(direct.REPORT / "frozen.json")["selection.json"])
    prev = read(direct.REPORT / "selection.json")["items"]
    titles = ["Source", "A", "B", "B+ coverage", "B1", "B2"]
    for j in range(0, len(SMOKE), 6):
        lines = []
        for i in SMOKE[j : j + 6]:
            t = items[i]
            if prev[i]["A"] != t["A"]:
                raise ValueError("Mismatched archived image")
            frames = [direct.canvas(rows[i])[0]]
            for entry in (t["A"], prev[i]["B"], t["mask"], t["B1"], t["B2"]):
                check(entry["png"], entry["sha256"])
                frames.append(np.asarray(Image.open(entry["png"])))
            lines.append((i, frames))
        panel(root / f"inspect_{j:02}.jpg", lines, titles)


@torch.inference_mode()
def run(stage, exp):
    root = c.local(c.BASE / exp)
    images = c.local(c.IMAGES / exp)
    _, _, rows = direct.inputs()
    if stage == "smoke":
        root.mkdir(exist_ok=False, parents=True)
        (root / "masks").mkdir()
        for k in ARMS:
            (images / k).mkdir(exist_ok=False, parents=True)
        write(root / "plan.json", plan())
        items = {}
        indices = SMOKE
    else:
        if read(root / "plan.json") != plan() or (root / "frozen.json").exists():
            raise ValueError("Plan drift or completed run")
        prior = read(root / "smoke.json")
        check(root / "plan.json", prior["plan"])
        items = {t["index"]: t for t in prior["items"]}
        if list(items) != SMOKE:
            raise ValueError("Smoke order changed")
        indices = [i for i in range(len(rows)) if i not in items]
    parser = FaceParser()
    for j, i in enumerate(indices):
        items[i] = infer(i, rows[i], parser, root, images)
        if j % 32 == 0 or stage == "smoke":
            print(i, items[i]["audit"], flush=True)
    if stage == "smoke":
        preview(rows, items, root)
        write(
            root / "smoke.json", dict(plan=digest(root / "plan.json"), items=list(items.values()))
        )
    else:
        ordered = [items[i] for i in range(len(rows))]
        c.check_selection(rows, ordered, ARMS)
        write(root / "selection.json", dict(items=ordered))
        keys = ("plan.json", "selection.json", "smoke.json")
        write(root / "frozen.json", {k: digest(root / k) for k in keys})
        print("sealed", digest(root / "frozen.json"), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["smoke", "rest"])
    ap.add_argument("exp", type=c.name)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    run(args.stage, args.exp)
