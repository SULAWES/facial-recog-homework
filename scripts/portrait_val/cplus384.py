"""One new render at most, starting at the frozen A expression, never at C."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

from .cplus_guard import isolate_cplus

if __name__ == "__main__":
    isolate_cplus()

import cv2
import numpy as np
import scipy
import torch
from PIL import Image, ImageDraw

from facial_recog.preprocessing.au import libreface_alignment_quad
from facial_recog.preprocessing.face_geometry import MediaPipeFaceLandmarker

from . import cplus_rules as solver
from . import motion384 as old
from .adapter import LivePortrait, place, warp
from .protocol import FIXED, ROOT, check, digest, load_png, read, write
from .selector import Selector

ARCHIVE = "f4df44f8a7e1a4cfa5bfbe3e9bf3badaaccb3edb6e789707e164268d1a1e8f02"
REPORT = ROOT / "portrait_val384_cplus"
NEW = Path("outputs/val/anonymized/portrait_val384_cplus")
TEN_FILES = ("plan.json", "ten.jsonl", "ten.json", "raw10.png", "comparison.png")
FINAL_FILES = ("check10.json", "remaining.jsonl", "remaining.json", "selection.json")
N = 384
REST = [i for i in range(N) if i not in old.TEN]


def fingerprints(names):
    return {name: digest(REPORT / name) for name in names}


def verify_seal(path, names):
    if read(REPORT / path) != fingerprints(names):
        raise ValueError(f"Invalid {path}")


def archive(rows):
    seal = old.REPORT / "frozen.json"
    check(seal, ARCHIVE)
    for name, sha in read(seal).items():
        check(old.REPORT / name, sha)
    pars = old.load_plan(rows)
    records = read(old.REPORT / "selection.json")["items"]
    solutions = []
    for row, r in zip(rows, records, strict=True):
        i = r["full_index"]
        old.verify(row, i, r["input"])
        slot = old.rules.choose_a(row["candidates"])["slot"]
        a = row["candidates"][slot]
        p = r["probe"]
        c = r["C"].copy()
        old.decide(a, c)
        if (
            slot != r["slot"]
            or a["proxy"] != r["proxy"]
            or a["sha256"] != r["A"]
            or row["source_geometry_digest"] != r["source_geometry_digest"]
            or a["mapping"] != r["mapping"]
            or c != r["C"]
            or c["png"] != f"{i}/C.png"
            or sorted(p["keep"] + [f["index"] for f in p["failures"]])
            != list(range(len(pars["D"])))
        ):
            raise ValueError(f"Changed archive at {i}")
        old.rules.array(a["mapping"], (2, 3))
        load_png(old.NEW / c["png"], c["sha256"])
        solutions.append(solver.solve_row(a, r, pars, old.MASK))
    actions = Counter(s["action"] for s in solutions)
    if actions["render"] > 321 or sum(s["status"] == "unchanged" for s in solutions) != 63:
        raise ValueError("Unexpected old scaling or render budget")
    folder = Path(__file__).parent
    files = ["cplus384.py", "cplus_guard.py", "cplus_rules.py", "run_cplus384.sh"]
    plan = dict(
        split="val",
        archive=ARCHIVE,
        pool=old.POOL_SHA,
        ten=old.TEN,
        options=solver.OPTIONS,
        scipy=scipy.__version__,
        code={f: digest(folder / f) for f in files},
        actions=actions,
        solutions=solutions,
    )
    return records, pars, plan


def raw_path(edit, action):
    return dict(base=old.CAND, reuse=old.NEW, render=NEW)[action] / edit["png"]


def validate(row, prior, sol, item):
    a = row["candidates"][prior["slot"]]
    for key in ("input", "full_index", "source_geometry_digest", "proxy", "slot", "A", "mapping"):
        if item[key] != prior[key]:
            raise ValueError(f"Changed {key}")
    action = sol["action"]
    t = item["Cplus"].copy()
    old.decide(a, t)
    if item["renders"] != int(action == "render") or item["action"] != action or item["Cplus"] != t:
        raise ValueError("Decision or render count changed")
    if action == "reuse" and t != prior["C"]:
        raise ValueError("Expected the raw C record")
    if action == "base" and (t["accepted"] or t["sha256"] != a["sha256"]):
        raise ValueError("Expected A")
    if action == "render" and t["png"] != f"{prior['full_index']}/Cplus.png":
        raise ValueError("Wrong raw path")
    load_png(raw_path(t, action), t["sha256"])
    for name in ("f_C", "f_plus"):
        old.rules.array(item[name], (12,))


def process(row, prior, sol, pars, proxies, lp, sel, smoke):
    start = time.perf_counter()
    a = row["candidates"][prior["slot"]]
    proxy = proxies[a["proxy"]]
    if proxy["seed"] != a["proxy_seed"]:
        raise ValueError("Wrong proxy seed")
    x, pts, five, box = old.checked_source(row)
    crop = np.asarray(row["crop"])
    np.testing.assert_array_equal(lp.crop(pts)[0], crop)
    driver = lp.encode(x, crop)
    ep = proxy["motion"]["exp"][0].cpu().numpy()
    np.testing.assert_array_equal(
        np.asarray(a["expression"]).reshape(21, 3),
        np.where(old.MASK, driver["exp"][0].cpu().numpy(), ep),
    )
    ref = sel.measure(x, five, box, pts)
    quad = torch.from_numpy(libreface_alignment_quad(pts)[None]).cuda()

    def standardize(v):
        return old.rules.standardize(v, pars["mean"], pars["std"])

    np.testing.assert_allclose(standardize(ref[2]), prior["f_source"], atol=1e-6)
    if smoke:
        y = load_png(old.CAND / a["png"], a["sha256"])
        np.testing.assert_allclose(
            standardize(old.au_raw(sel, y, quad)), prior["f_base"], atol=1e-6
        )
        score = sel.score(ref, sel.measure(y, five, box, pts))
        np.testing.assert_allclose(score["errors"], a["errors"], atol=1e-6)
        if score["passed"] != a["passed"]:
            raise ValueError("Screen differs")
    action = sol["action"]
    if action == "base":
        failure = "no_directions" if sol["status"] == "no_directions" else "zero_step"
        edit = dict(valid=False, failure=failure, png=a["png"], sha256=a["sha256"])
    elif action == "reuse":
        edit = prior["C"].copy()
    else:
        exp = np.array(sol["expression"], np.float32).reshape(1, 21, 3)
        raw = lp.render(proxy["motion"], driver, torch.from_numpy(exp).cuda())
        high = place(raw, proxy["inverse"], proxy["rgb"])
        img = warp(high, np.asarray(a["mapping"]), 256, cv2.BORDER_REPLICATE)
        file = NEW / str(prior["full_index"]) / "Cplus.png"
        file.parent.mkdir(exist_ok=False)
        with file.open("xb") as stream:
            Image.fromarray(img).save(stream, format="PNG")
        edit = dict(valid=False, png=str(file.relative_to(NEW)), sha256=digest(file))
        y = load_png(file, edit["sha256"])
        try:
            edit.update(sel.score(ref, sel.measure(y, five, box, pts)))
        except ValueError as exc:
            edit["failure"] = str(exc)
    old.decide(a, edit)
    # Measure raw motion on the source quad even if candidate detection failed.
    c = prior["C"]
    f_c = standardize(old.au_raw(sel, load_png(old.NEW / c["png"], c["sha256"]), quad))
    f_plus = (
        f_c
        if action == "reuse"
        else standardize(old.au_raw(sel, load_png(raw_path(edit, action), edit["sha256"]), quad))
    )
    torch.cuda.synchronize()
    result = {
        k: prior[k]
        for k in ("input", "full_index", "source_geometry_digest", "proxy", "slot", "A", "mapping")
    }
    return dict(
        **result,
        Cplus=edit,
        action=action,
        renders=int(action == "render"),
        f_C=f_c.tolist(),
        f_plus=f_plus.tolist(),
        seconds=time.perf_counter() - start,
    )


def panel(rows, records, items, raw):
    tile = 192
    sheet = Image.new("RGB", (4 * tile, 10 * tile + 22), "white")
    draw = ImageDraw.Draw(sheet)
    labels = ["Source", "A", "C raw" if raw else "C", "C+ raw" if raw else "C+"]
    for j, label in enumerate(labels):
        draw.text((j * tile + 4, 4), label, fill="black")
    for k, i in enumerate(old.TEN):
        r, t = records[i], items[i]["Cplus"]
        a = rows[i]["candidates"][r["slot"]]
        base = old.selected_png(a, r, "A")
        plus = (
            load_png(raw_path(t, items[i]["action"]), t["sha256"]) if raw or t["accepted"] else base
        )
        images = [old.checked_source(rows[i])[0], base, old.selected_png(a, r, "C", raw), plus]
        for j, img in enumerate(images):
            sheet.paste(
                Image.fromarray(img).resize((tile, tile), Image.Resampling.LANCZOS),
                (j * tile, k * tile + 22),
            )
    with (REPORT / ("raw10.png" if raw else "comparison.png")).open("xb") as f:
        sheet.save(f, format="PNG")


def collect(rows, records, plan, smoke):
    items = {}
    for label, ids in [("ten", old.TEN)] if smoke else [("ten", old.TEN), ("remaining", REST)]:
        lines = (REPORT / f"{label}.jsonl").read_text().splitlines()
        for j, line in zip(ids, lines, strict=True):
            t = json.loads(line)
            validate(rows[j], records[j], plan["solutions"][j], t)
            items[j] = t
    return items


def sealed():
    verify_seal("frozen.json", FINAL_FILES)
    verify_seal("check10.json", TEN_FILES)
    rows = old.pool()
    records, _, plan = archive(rows)
    if read(REPORT / "plan.json") != plan:
        raise ValueError("Changed plan")
    items = collect(rows, records, plan, False)
    ordered = [items[i] for i in range(N)]
    if read(REPORT / "selection.json") != dict(split="val", items=ordered):
        raise ValueError("Changed order or choices")
    return plan, ordered


@torch.inference_mode()
def main(stage):
    start = time.time()
    smoke = stage == "ten"
    rows = old.pool()
    records, pars, plan = archive(rows)
    print("Verified all steps", plan["actions"], flush=True)
    if smoke:
        REPORT.mkdir(parents=True, exist_ok=False)
        NEW.mkdir(parents=True, exist_ok=False)
        write(REPORT / "plan.json", plan)
    else:
        verify_seal("check10.json", TEN_FILES)
        if plan != read(REPORT / "plan.json"):
            raise ValueError("Inputs or solver changed")
    cache = old.metadata()
    check(old.DETECTOR, FIXED[Path(old.DETECTOR)])
    label = "ten" if smoke else "remaining"
    with MediaPipeFaceLandmarker(old.DETECTOR) as det, (REPORT / f"{label}.jsonl").open("x") as log:
        lp, sel = LivePortrait(), Selector(det)
        if sel.au.metadata != cache["au"]:
            raise ValueError("AU teacher changed")
        sel.restore(old.CACHE / "calibration.npz", cache["sha256"])
        np.testing.assert_array_equal(pars["b"], sel.bound.cpu().numpy()[old.MASK])
        proxies = old.proxy_cache(lp, det, False)
        for j in old.TEN if smoke else REST:
            try:
                item = process(
                    rows[j], records[j], plan["solutions"][j], pars, proxies, lp, sel, smoke
                )
            except Exception as exc:
                print(json.dumps(dict(index=j, fatal=str(exc))), file=log)
                raise
            print(json.dumps(item, allow_nan=False), file=log, flush=True)
            print(j, item["action"], item["Cplus"]["reason"], flush=True)
    items = collect(rows, records, plan, smoke)
    if smoke:
        panel(rows, records, items, True)
        panel(rows, records, items, False)
    else:
        write(REPORT / "selection.json", dict(split="val", items=[items[i] for i in range(N)]))
    info = dict(seconds=time.time() - start, peak_mib=torch.cuda.max_memory_allocated() / 2**20)
    write(REPORT / f"{label}.json", info)
    if smoke:
        write(REPORT / "check10.json", fingerprints(TEN_FILES))
    else:
        write(REPORT / "frozen.json", fingerprints(FINAL_FILES))
    print("Sealed", len(items), info, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["ten", "generate"])
    cv2.setNumThreads(0)
    torch.set_num_threads(2)
    main(ap.parse_args().stage)
