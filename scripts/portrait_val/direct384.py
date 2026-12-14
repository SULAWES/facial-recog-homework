"""Locked A = final C+ (including fallback), B = direct composite. No new renders."""

import argparse
import os
import sys
import time
from pathlib import Path

from .isolation import isolate

if __name__ == "__main__":
    isolate()

    def guard(event, args):
        if event == "import" and args[0].startswith("scripts.portrait_val.score"):
            raise PermissionError("Scoring during generation")
        if event == "open" and isinstance(args[0], (str, bytes)):
            path = Path(os.fsdecode(args[0])).resolve()
            if "evaluation" in path.parts or (path.suffix == ".npz" and "outputs" in path.parts):
                raise PermissionError(f"Offline evidence: {path}")
            if "facial-recog-homework" in path.parts and args[2] & (
                os.O_WRONLY | os.O_RDWR | os.O_TRUNC | os.O_CREAT | os.O_APPEND
            ):
                raise PermissionError(f"Read-only archive: {path}")

    sys.addaudithook(guard)

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from facial_recog.datasets.manifest import read_manifest, selected_indices
from facial_recog.preprocessing.face_geometry import load_geometry

from .direct_composite import SHA, FaceParser, composite
from .protocol import BANK, FIXED, GEOM, PINS, ROOT, check, digest, load_png, read, write
from .subset384 import SUBSET, SUBSET_SHA, source

ARCHIVE = Path("../facial-recog-homework").resolve()
IMAGES = Path("outputs/val/anonymized")
NAME = "portrait_val384_direct"
NEW = IMAGES / NAME
REPORT = ROOT / NAME
CP = ARCHIVE / ROOT / "portrait_val384_cplus"
DRAFT = "3d7c7a04ffea08a25b94ceb389a23d9918ced2218c09781fce8561c5b21806f2"
FINAL = "aeb8fc8e494197a7bf79e9215e3e70b8eb3339fe64a9e7fe3c39ef84db9182dc"
SEAL = "0dae9bfa9ca9462bd5d7253e86bcbe5121f8a88138d05d9beb974429deb32b9b"
RANDOM = np.random.default_rng(42).choice(384, 32, replace=False).tolist()


def historical(row, record):
    draft = row["candidates"][record["slot"]]
    edit = record["Cplus"]
    if (
        any(row[k] != record[k] for k in ("input", "full_index", "source_geometry_digest"))
        or draft["sha256"] != record["A"]
        or draft["proxy"] != record["proxy"]
        or draft["mapping"] != record["mapping"]
        or np.linalg.det(np.asarray(draft["mapping"])[:, :2]) <= 0
    ):
        raise ValueError("Mismatched historical source, proxy or placement")
    if edit["accepted"]:
        name = {"render": "portrait_val384_cplus", "reuse": "portrait_val384_motion"}[
            record["action"]
        ]
        candidate = edit
    else:
        name, candidate = "portrait_val384/candidates", draft
    if candidate["sha256"] != edit["final_sha256"]:
        raise ValueError("Wrong final C+ selection")
    return dict(
        png=str(ARCHIVE / IMAGES / name / candidate["png"]),
        sha256=candidate["sha256"],
        fallback=not edit["accepted"],
        proxy=record["proxy"],
        slot=record["slot"],
        action=record["action"],
        mapping=record["mapping"],
    )


def inputs():
    pool = ARCHIVE / ROOT / "portrait_val384/selection.json"
    check(pool, DRAFT)
    check(CP / "frozen.json", SEAL)
    check(CP / "selection.json", FINAL)
    check(ARCHIVE / SUBSET, SUBSET_SHA)
    check(PINS["manifest"], FIXED[Path(PINS["manifest"])])
    check(ARCHIVE / BANK / "manifest.json", FIXED[BANK / "manifest.json"])
    full = [
        r
        for r in read_manifest(PINS["manifest"], "val")
        if (GEOM / Path(r.path).with_suffix(".npz")).is_file()
    ]
    ix = selected_indices(ARCHIVE / SUBSET, full)
    rows = read(pool)["items"]
    prior = read(CP / "selection.json")
    if len(full) != 2604 or len(ix) != 384 or prior["split"] != "val":
        raise ValueError("Wrong Pins Val subset")
    for i, row, t in zip(ix, rows, prior["items"], strict=True):
        if row["input"] != full[i].path or row["full_index"] != i:
            raise ValueError("Row order mismatch")
        row["A"] = historical(row, t)
    if sum(r["A"]["fallback"] for r in rows) != 59:
        raise ValueError("Fallback count changed")
    return full, ix, rows


def canvas(row):
    rgb, pts, five, box, signature = source(row["input"])
    if signature != row["source_geometry_digest"] or list(box) != row["box"]:
        raise ValueError("Source or geometry drift")
    np.testing.assert_array_equal(five, row["five"])
    return rgb, pts, five


def save(path, img):
    with path.open("xb") as stream:
        img.save(stream, format="PNG")
    return dict(png=str(path), sha256=digest(path))


def panel(rows, items, indices, path):
    tile = 256
    img = Image.new("RGB", (5 * tile, 28 + len(indices) * (tile + 18)), "#151c26")
    draw = ImageDraw.Draw(img)
    for j, label in enumerate(["Source", "Proxy", "A   C+ final", "Alpha", "B   Direct"]):
        draw.text((j * tile + 6, 6), label, fill="white")
    bank = read(ARCHIVE / BANK / "manifest.json")["items"]
    for y, i in enumerate(indices):
        r, rec = rows[i], items[i]
        idx = rec["A"]["proxy"]
        proxy = ARCHIVE / BANK / f"proxy_{idx:03}.png"
        check(proxy, bank[idx]["image_sha256"])
        images = [Image.fromarray(canvas(r)[0]), Image.open(proxy)]
        images.extend(Image.open(rec[k]["png"]) for k in ("A", "mask", "B"))
        top = 28 + y * (tile + 18)
        for j, im in enumerate(images):
            img.paste(
                im.convert("RGB").resize((tile, tile), Image.Resampling.LANCZOS), (j * tile, top)
            )
        note = "   C+ fallback" if rec["A"]["fallback"] else ""
        draw.text((6, top + tile + 2), f"#{i:03}   proxy {idx:02}{note}", fill="white")
    save(path, img)


def protocol():
    files = [Path(__file__), Path(__file__).with_name("direct_composite.py")]
    return dict(
        code={f.name: digest(f) for f in files},
        parser=SHA,
        selection=FINAL,
        canvas=[256, 256],
        split="val",
        random32=RANDOM,
        seed=42,
    )


def validate(rows, items):
    for i, (r, item) in enumerate(zip(rows, items, strict=True)):
        if item["input"] != r["input"] or item["A"] != r["A"] or item["index"] != i:
            raise ValueError("Mismatched row")
        load_png(item["A"]["png"], item["A"]["sha256"])
        b = load_png(item["B"]["png"], item["B"]["sha256"])
        mask = item["mask"]
        check(mask["png"], mask["sha256"])
        alpha = np.asarray(Image.open(mask["png"]))
        x = canvas(r)[0]
        if alpha.shape != (256, 256) or not np.array_equal(x[alpha == 0], b[alpha == 0]):
            raise ValueError("Changed outside mask")


def main(stage):
    start = time.perf_counter()
    _, _, rows = inputs()
    if stage == "ten":
        REPORT.mkdir(parents=True, exist_ok=False)
        NEW.mkdir(parents=True, exist_ok=False)
        (REPORT / "masks").mkdir()
        write(REPORT / "plan.json", protocol())
        items = []
    else:
        for name, sha in read(REPORT / "check10.json").items():
            check(REPORT / name, sha)
        if read(REPORT / "plan.json") != protocol():
            raise ValueError("Protocol changed after smoke")
        items = read(REPORT / "ten.json")["items"]
        validate(rows[:10], items)

    parser = FaceParser()
    for i in range(len(items), 10 if stage == "ten" else 384):
        row = rows[i]
        rgb, points, five = canvas(row)
        a = row["A"]
        aligned = load_png(a["png"], a["sha256"])
        g = load_geometry(GEOM / Path(row["input"]).with_suffix(".npz"))
        torch.cuda.synchronize()
        tick = time.perf_counter()
        labels = parser(rgb, aligned)
        b, mask, audit = composite(rgb, aligned, g.inner_face_mask, points, five, labels)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - tick
        items.append(
            dict(
                index=i,
                full_index=row["full_index"],
                input=row["input"],
                A=a,
                B=save(NEW / f"{i:03}.png", Image.fromarray(b)),
                mask=save(REPORT / "masks" / f"{i:03}.png", Image.fromarray(mask)),
                audit=audit,
                seconds=elapsed,
            )
        )
        if i < 10 or i % 32 == 0:
            print(i, audit, flush=True)
    elapsed = time.perf_counter() - start
    validate(rows[: len(items)], items)
    if stage == "ten":
        panel(rows, items, range(10), REPORT / "first10.png")
        write(REPORT / "ten.json", dict(items=items, seconds=elapsed))
        names = ("plan.json", "ten.json", "first10.png")
        write(REPORT / "check10.json", {k: digest(REPORT / k) for k in names})
    else:
        write(REPORT / "selection.json", dict(items=items, remaining_seconds=elapsed))
        names = ("check10.json", "selection.json", "plan.json")
        write(REPORT / "frozen.json", {k: digest(REPORT / k) for k in names})
        panel(rows, items, RANDOM, REPORT / "random32.png")
        for i in range(0, 384, 16):
            panel(rows, items, range(i, i + 16), REPORT / f"comparison_{i:03}.png")
    print(stage, len(items), elapsed, digest(REPORT / names[1]), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["ten", "rest"])
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    main(ap.parse_args().stage)
