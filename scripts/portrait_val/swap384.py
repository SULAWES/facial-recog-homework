"""Generate S and freeze the five registered arms. No access to evaluation artifacts."""

import argparse
import csv
import json
import time
from pathlib import Path

from .swap_guard import isolate_swap

if __name__ == "__main__":
    isolate_swap()

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from facial_recog.preprocessing.face_geometry import MediaPipeFaceLandmarker, load_geometry

from . import motion384 as old
from . import simswap224 as sim
from .protocol import BANK, FIXED, GEOM, PINS, ROOT, check, digest, load_png, read, write
from .selector import Selector
from .swap_rules import N, design, ledger_counts, select, verify_choices

REPORT = ROOT / "portrait_val384_swap224"
NEW = Path("outputs/val/anonymized/portrait_val384_swap224")
REST = [i for i in range(N) if i not in old.TEN]
STAGES = {"ten": old.TEN, "rest": REST}
TEN_FILES = ["plan.json", "check_crops.png", "comparison.png", "ten_render.json", "ten_screen.json"]
FINAL_FILES = ["check10.json", "rest_render.json", "rest_screen.json", "selection.json"]


def hashes(files):
    return {f: digest(REPORT / f) for f in files}


def plan():
    folder = Path(__file__).parent
    names = [
        "swap_rules.py",
        "swap_guard.py",
        "simswap224.py",
        "swap384.py",
        "swap_assets.json",
        "run_swap384.sh",
        "selector.py",
        "motion_rules.py",
        "adapter.py",
        "protocol.py",
        "subset384.py",
        "isolation.py",
    ]
    return dict(
        **design(),
        pool=old.POOL_SHA,
        cache=old.CACHE_SHA,
        ten=old.TEN,
        bank=FIXED[BANK / "manifest.json"],
        config=dict(
            size=sim.SIZE,
            mask="inner_face_mask",
            feather=sim.FEATHER,
            batch=4,
            template="None",
            source="proxy",
            target="geometry_canvas",
            device="cuda",
        ),
        code={f: digest(folder / f) for f in names},
    )


def inputs():
    rows = old.pool()
    manifest = Path(PINS["manifest"])
    check(manifest, FIXED[manifest])
    with manifest.open() as f:
        paths = [
            r["path"]
            for r in csv.DictReader(f)
            if r["split"] == "val" and (GEOM / Path(r["path"]).with_suffix(".npz")).is_file()
        ]
    order = [r["full_index"] for r in rows]
    if len(paths) != 2604 or order != sorted(set(order)):
        raise ValueError("Pins Val order changed")
    check(BANK / "manifest.json", FIXED[BANK / "manifest.json"])
    bank = read(BANK / "manifest.json")["items"]
    if len(bank) != 64:
        raise ValueError("Changed proxy bank")
    for i, b in enumerate(bank):
        check(proxy_path(i), b["image_sha256"])
    for r in rows:
        idx = r["full_index"]
        if r["input"] != paths[idx] or any(
            c["proxy_seed"] != bank[c["proxy"]]["seed"] for c in r["candidates"]
        ):
            raise ValueError("Mismatched Val input or proxy")
    return rows, bank


def proxy_path(i):
    return BANK / f"proxy_{i:03}.png"


def proxy(i):
    rgb = np.array(Image.open(proxy_path(i)).convert("RGB"))
    eyes = torch.load(old.CACHE / f"{i}.pt", weights_only=True, map_location="cpu")["eyes"].numpy()
    return rgb, eyes


def save(path, array):
    with path.open("xb") as f:
        Image.fromarray(array).save(f, format="PNG")
    return dict(png=str(path), sha256=digest(path))


def render_one(row, bank, model, identities):
    idx = row["full_index"]
    old.verify(row, idx, row["input"])
    x, _, five, _ = old.checked_source(row)
    folder = NEW / str(idx)
    folder.mkdir(exist_ok=False)
    group = []
    for slot, i in enumerate(row["proxies"]):
        group.append(
            dict(
                slot=slot,
                proxy=i,
                proxy_seed=bank[i]["seed"],
                proxy_sha=bank[i]["image_sha256"],
                corrected=False,
                valid=False,
                transform=identities[i][0],
            )
        )
    result = dict(
        full_index=idx,
        input=row["input"],
        source_geometry_digest=row["source_geometry_digest"],
        box=row["box"],
        five=row["five"],
        candidates=group,
    )
    try:
        tr = sim.alignment(five, model.estimate)
        inner = load_geometry(GEOM / Path(row["input"]).with_suffix(".npz")).inner_face_mask
        alpha = sim.alpha_mask(inner, tr)
        target = sim.crop(x, tr)
        result.update(
            transform=tr,
            mask=save(folder / "mask.png", alpha),
            crop=save(folder / "target.png", target),
        )
        patches = model.swap(target, [identities[i][1] for i in row["proxies"]])
    except ValueError as exc:
        for c in group:
            c["failure"] = str(exc)
        return result
    for c, patch in zip(group, patches, strict=True):
        try:
            y = sim.compose(x, patch, tr, alpha)
        except ValueError as exc:
            c["failure"] = str(exc)
            continue
        c.update(save(folder / f"{c['slot']}.png", y))
        load_png(c["png"], c["sha256"])
    return result


def proxy_features(selector, i):
    rgb, eyes = proxy(i)
    small = np.array(Image.fromarray(rgb).resize((256, 256), Image.Resampling.LANCZOS))
    return selector.identities(small, (eyes + 0.5) * 256 / len(rgb) - 0.5)


def screen_one(row, result, sel, smoke):
    x, pts, five, box = old.checked_source(row)
    drafts = [
        dict(c, png=str(old.CAND / c["png"])) if "png" in c else c.copy() for c in row["candidates"]
    ]
    ref = sel.measure(x, five, box, pts)
    if smoke:
        first = drafts[0]
        repeat = sel.score(
            ref, sel.measure(load_png(first["png"], first["sha256"]), five, box, pts)
        )
        np.testing.assert_allclose(repeat["errors"], first["errors"], atol=1e-6)
        features = [proxy_features(sel, i) for i in row["proxies"]]
    for c in result["candidates"]:
        if "png" not in c:
            continue
        img = load_png(c["png"], c["sha256"])
        try:
            y = sel.measure(img, five, box, pts)
            c.update(sel.score(ref, y))
        except ValueError as exc:
            c["failure"] = str(exc)
            continue
        if smoke:
            # Compare re-detected identities with the four assigned donors, never used to rank.
            c["check_cosines"] = [[float(f[k] @ y[0][k + 2]) for f in features] for k in range(2)]
    result["candidates"] = drafts + result["candidates"]
    result["choices"] = select(row["full_index"], result["candidates"])
    return result


def log_rows(label, ids):
    meta = read(REPORT / f"{label}.json")
    path = REPORT / f"{label}.jsonl"
    check(path, meta["log"])
    check(REPORT / "plan.json", meta["plan"])
    return dict(zip(ids, map(json.loads, path.read_text().splitlines()), strict=True))


def execute(stage, part, rows, bank, cache, start):
    ids = STAGES[stage]
    label = stage + "_" + part

    def run(fn):
        path = REPORT / f"{label}.jsonl"
        with path.open("x") as log:
            for i in ids:
                tick = time.perf_counter()
                try:
                    r = fn(i)
                    torch.cuda.synchronize()
                    r[part + "_seconds"] = time.perf_counter() - tick
                except Exception as exc:
                    print(json.dumps(dict(index=i, fatal=str(exc))), file=log)
                    raise
                print(json.dumps(r, allow_nan=False), file=log, flush=True)
                if stage == "ten" or i % 25 == 0:
                    print(label, i, flush=True)
        timing = dict(
            seconds=time.time() - start,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            log=digest(path),
            plan=digest(REPORT / "plan.json"),
            rows=len(ids),
        )
        write(REPORT / f"{label}.json", timing)
        print(label, timing, flush=True)

    if part == "render":
        model = sim.SimSwap224()
        identities = []
        for j in range(len(bank)):
            image, five = proxy(j)
            tr = sim.alignment(five, model.estimate)
            identities.append((tr, model.identity(image, tr)))
        run(lambda i: render_one(rows[i], bank, model, identities))
    else:
        rendered = log_rows(stage + "_render", ids)
        check(old.DETECTOR, FIXED[Path(old.DETECTOR)])
        with MediaPipeFaceLandmarker(old.DETECTOR) as det:
            sel = Selector(det)
            sel.restore(old.CACHE / "calibration.npz", cache["sha256"])
            if sel.au.metadata != cache["au"]:
                raise ValueError("AU teacher changed")
            run(lambda i: screen_one(rows[i], rendered[i], sel, stage == "ten"))


def validate(rows, bank, stage, cache):
    ids = STAGES[stage]
    renders = log_rows(stage + "_render", ids)
    items = log_rows(stage + "_screen", ids)
    check(old.CACHE / "calibration.npz", cache["sha256"])
    with np.load(old.CACHE / "calibration.npz") as f:
        refs = f["references"]
    thresholds = np.quantile(refs, 0.99, axis=0)
    for i in ids:
        row, item, r = rows[i], items[i], renders[i]
        idx = row["full_index"]
        for k in ("input", "full_index", "source_geometry_digest", "box", "five"):
            if item[k] != row[k] or r[k] != row[k]:
                raise ValueError("Swapped source geometry")
        for k, v in r.items():
            if k != "candidates" and item[k] != v:
                raise ValueError("Render evidence changed")
        if "mask" in r:
            for k in ("mask", "crop"):
                check(r[k]["png"], r[k]["sha256"])
        cs = item["candidates"]
        for j, c in enumerate(cs):
            if j < 4:
                prev = row["candidates"][j].copy()
                if "png" in prev:
                    prev["png"] = str(old.CAND / prev["png"])
                if prev != c:
                    raise ValueError("Changed L draft")
            else:
                before = r["candidates"][j - 4]
                if any(c[k] != v for k, v in before.items() if k != "valid"):
                    raise ValueError("Different S render")
                if (
                    c["proxy_sha"] != bank[c["proxy"]]["image_sha256"]
                    or c["proxy_seed"] != bank[c["proxy"]]["seed"]
                ):
                    raise ValueError("S proxy mismatch")
                if "png" in c and c["png"] != str(NEW / str(idx) / f"{j - 4}.png"):
                    raise ValueError("Wrong S path")
            if "png" in c:
                load_png(c["png"], c["sha256"])
            if c["valid"]:
                cos = old.rules.array(c["cosine"], (4,))
                if c["passed"] != bool((cos < thresholds).all()) or c["risk"] != float(
                    (refs <= cos).mean(0).max()
                ):
                    raise ValueError("Privacy screen mismatch")
        verify_choices(idx, cs, item["choices"])
    return items


def panel(rows, items, crops):
    names = (
        ["Pins", "Proxy 0", "Target 224", "Alpha", "S0"]
        if crops
        else ["Pins", "L0", "S0", "S1", "S2", "S3"]
    )
    tile = 192
    sheet = Image.new("RGB", (len(names) * tile, 10 * tile + 22), "white")
    draw = ImageDraw.Draw(sheet)
    for j, n in enumerate(names):
        draw.text((j * tile + 4, 4), n, fill="black")
    for y, i in enumerate(old.TEN):
        r = items[i]
        images = [Image.fromarray(old.checked_source(rows[i])[0])]
        if crops:
            images.append(Image.open(proxy_path(r["candidates"][4]["proxy"])).convert("RGB"))
            images.extend(
                Image.open(r[k]["png"]).convert("RGB") if k in r else None for k in ("crop", "mask")
            )
        for j in [4] if crops else [0, 4, 5, 6, 7]:
            c = r["candidates"][j]
            images.append(Image.fromarray(load_png(c["png"], c["sha256"])) if "png" in c else None)
        for j, image in enumerate(images):
            pos = (j * tile, y * tile + 22)
            if image is None:
                draw.text(pos, "FAILED", fill="red")
            else:
                sheet.paste(image.resize((tile, tile), Image.Resampling.LANCZOS), pos)
    with (REPORT / ("check_crops.png" if crops else "comparison.png")).open("xb") as f:
        sheet.save(f, format="PNG")


def replay():
    if read(REPORT / "frozen.json") != hashes(FINAL_FILES) or read(
        REPORT / "check10.json"
    ) != hashes(TEN_FILES):
        raise ValueError("Incomplete seal")
    if read(REPORT / "plan.json") != plan():
        raise ValueError("Changed protocol")
    rows, bank = inputs()
    cache = old.metadata()
    by_id = {i: r for stage in STAGES for i, r in validate(rows, bank, stage, cache).items()}
    items = [by_id[i] for i in range(N)]
    if read(REPORT / "selection.json") != dict(
        split="val", counts=ledger_counts(items), items=items
    ):
        raise ValueError("Changed selection or order")
    return items


@torch.inference_mode()
def main(stage, part):
    start = time.time()
    rows, bank = inputs()
    cache = old.metadata()
    if stage == "ten" and part == "render":
        REPORT.mkdir(parents=True, exist_ok=False)
        NEW.mkdir(parents=True, exist_ok=False)
        write(REPORT / "plan.json", plan())
    elif read(REPORT / "plan.json") != plan():
        raise ValueError("Protocol changed")
    if stage == "rest" and read(REPORT / "check10.json") != hashes(TEN_FILES):
        raise ValueError("Incomplete engineering check")
    execute(stage, part, rows, bank, cache, start)
    if part == "render":
        return
    by_id = validate(rows, bank, stage, cache)
    if stage == "ten":
        panel(rows, by_id, True)
        panel(rows, by_id, False)
        write(REPORT / "check10.json", hashes(TEN_FILES))
        print(ledger_counts(list(by_id.values())))
        return
    by_id.update(validate(rows, bank, "ten", cache))
    items = [by_id[i] for i in range(N)]
    counts = ledger_counts(items)
    write(REPORT / "selection.json", dict(split="val", counts=counts, items=items))
    write(REPORT / "frozen.json", hashes(FINAL_FILES))
    print("Frozen", counts, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=list(STAGES))
    ap.add_argument("part", choices=["render", "screen"])
    args = ap.parse_args()
    cv2.setNumThreads(0)
    torch.set_num_threads(2)
    main(args.stage, args.part)
