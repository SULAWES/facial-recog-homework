"""Generate, resume, audit and seal each D++ budget before formal evaluation."""

import argparse
import fcntl
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from ..anon import contract as c

if __name__ == "__main__":
    c.protect()

import cv2
import numpy as np
import torch
from PIL import Image

from facial_recog.preprocessing.face_geometry import MediaPipeFaceLandmarker

from .. import direct384 as direct
from ..anon import plus, render
from ..protocol import check, digest, load_png, read, write
from ..subset384 import DETECTOR
from . import bank, correction, forecast, pipeline, priors, rank, sources, targets

HISTORICAL = [47, 186, 287, 311, 307, 30, 29]
SMOKE = HISTORICAL + [i for i in direct.RANDOM[:5] if i not in HISTORICAL]
FIELDS = ("input", "full_index", "source_geometry_digest", "box", "five")
ARMS = {"standard": rank.STANDARD, "refined": rank.REFINED, **rank.STAGED}
SEALS = ("plan.json", "smoke.json", "selection.json")


def recipe(mode, model):
    dependency = plus.recipe(SimpleNamespace(model=model, votes=targets.VOTES))
    modules = [Path(__file__), pipeline.__file__, rank.__file__, bank.__file__, sources.__file__]
    if mode == "scout":
        modules.extend([priors.__file__, forecast.__file__])
        dependency["predictor"] = digest(c.local(c.CKPT / forecast.DEFAULT / "complete.json"))
    if mode == "refined":
        modules.append(correction.__file__)
        dependency["correction"] = digest(c.local(pipeline.EYE_CONTROL / "complete.json"))
    return dict(
        model=model, mode=mode, dependency=dependency, bank=bank.binding(),
        proxy_cache=digest(c.local(c.DATA / bank.DEFAULT / "complete.json")),
        code={Path(f).name: digest(f) for f in modules}, sources=sources.ARCHIVES,
    )


def plan_for(mode, model, prior, rows):
    binding = recipe(mode, model)
    arms = list(ARMS[mode])
    if prior:
        parent = c.local(c.BASE / c.name(prior))
        seal = read(parent / "frozen.json")
        if set(seal) != set(SEALS):
            raise ValueError("Incomplete dev generation")
        for f, sha in seal.items():
            check(parent / f, sha)
        dev = read(parent / "plan.json")
        if (dev["recipe"] != binding or dev["arms"] != arms or dev["prior"] is not None
                or dev["n"] != 384):
            raise ValueError("Budget or implementation changed after dev")
        parent_sha = digest(parent / "frozen.json")
    else:
        parent_sha = None
    if len(rows) != (2220 if prior else 384):
        raise ValueError("Incorrect cohort")
    return dict(
        split="val", n=len(rows), arms=arms, recipe=binding, prior=parent_sha,
        prior_run=prior, smoke=list(range(6)) if prior else SMOKE,
        order=[[t["input"], t["full_index"]] for t in rows],
    )


def source(row):
    """Prohibit historical traces and proxy IDs in the production input."""
    x = render.source(dict(**{k: row[k] for k in FIELDS}, A={"proxy": 0}))
    del x["proxy"]
    return x


def bind(meta, row):
    # Only now, after all production choices, attach the D+ same-proxy control.
    old = row["choice"]["proxy"]
    if meta["mode"] in ("standard", "refined"):
        ids = [v["proxy"] for v in meta["proposals"]]
        meta["choices"]["Same"] = ids.index(old)
    if meta["choices"] != rank.replay(meta, row["full_index"], old):
        raise ValueError("Cannot replay independent choices")


def selected(meta, slot, key):
    t = meta["proposals"][slot]
    timing = meta["standard"] if meta["mode"] == "refined" and key != "Refined" else meta
    return dict(
        png=t["png"], sha256=t["sha256"],
        seconds=timing["seconds"], peak_bytes=timing["peak_bytes"],
    )


def save_row(parent, i, row, sha, data, workers):
    images, layers, mixes, alpha, meta = data
    bind(meta, row)
    folder = c.local(parent / f"{i:04}")
    if folder.exists():
        raise FileExistsError(folder)
    tmp = Path(tempfile.mkdtemp(dir=parent, prefix=f".{i:04}_"))

    def save(file, rgb):
        rec = direct.save(tmp / file, Image.fromarray(rgb))
        rec["png"] = str(folder / file)
        return rec

    def proposal(j, rgb, layer, mix):
        return dict(
            **save(f"{j:02}.png", rgb), layer=save(f"{j:02}_layer.png", layer),
            mix=save(f"{j:02}_mix.png", mix),
        )

    result = dict(
        **{k: row[k] for k in FIELDS}, index=i, plan=sha,
        mask=save("support.png", alpha), **meta,
    )
    triples = zip(images, layers, mixes, strict=True)
    jobs = [workers.submit(proposal, j, *values) for j, values in enumerate(triples)]
    for entry, job in zip(result["proposals"], jobs, strict=True):
        entry.update(job.result())
    for key, slot in result["choices"].items():
        result[key] = selected(result, slot, key)
    write(tmp / "trace.json", result)
    tmp.rename(folder)


def verify_row(folder, row, i, sha, mode, proxies):
    t = read(folder / "trace.json")
    if (t["index"] != i or t["plan"] != sha or t["mode"] != mode
            or any(t[k] != row[k] for k in FIELDS)):
        raise ValueError("Row or plan drift")
    choices = rank.replay(t, row["full_index"], row["choice"]["proxy"], proxies)
    if (choices != t["choices"] or set(choices) != set(ARMS[mode])
            or any(t[key] != selected(t, slot, key) for key, slot in choices.items())):
        raise ValueError("Wrong selected image")
    if (t["adapted"] != len(t["proposals"]) or t["seconds"] <= 0 or t["peak_bytes"] <= 0
            or t["attempted"] != (len(t["drafts"]) if mode in rank.STAGED else 16)):
        raise ValueError("Incorrect inference cost")
    if mode == "refined" and not all(
        0 < t["standard"][k] <= t[k] for k in ("seconds", "peak_bytes")
    ):
        raise ValueError("Incorrect parent cost")

    def verify(record, filename):
        if record["png"] != str(c.local(folder / filename)):
            raise ValueError("Candidate path changed")
        check(record["png"], record["sha256"])

    verify(t["mask"], "support.png")
    check(row["mask"]["png"], row["mask"]["sha256"])
    with Image.open(t["mask"]["png"]) as im, Image.open(row["mask"]["png"]) as old:
        alpha = np.asarray(im)
        np.testing.assert_array_equal(alpha, np.asarray(old))
    if alpha.shape != (256, 256) or alpha.dtype != np.uint8 or not alpha.any():
        raise ValueError("Invalid support")
    for j, entry in enumerate(t["proposals"]):
        verify(entry, f"{j:02}.png")
        verify(entry["layer"], f"{j:02}_layer.png")
        verify(entry["mix"], f"{j:02}_mix.png")
    x = direct.canvas(row)[0]
    for j in set(choices.values()):
        z = t["proposals"][j]
        y = load_png(z["png"], z["sha256"])
        np.testing.assert_array_equal(x[alpha == 0], y[alpha == 0])
    return t


def reopen(run, full_rows):
    """Scoring requires the exact source pairing, recipe, choices and PNGs."""
    root = c.local(c.BASE / c.name(run))
    seal = read(root / "frozen.json")
    if set(seal) != set(SEALS):
        raise ValueError("Incomplete generation seal")
    for k, sha in seal.items():
        check(root / k, sha)
    plan = read(root / "plan.json")
    recipe = plan["recipe"]
    mode = recipe["mode"]
    rows = full_rows[384:] if plan["prior"] else full_rows[:384]
    if plan != plan_for(mode, recipe["model"], plan["prior_run"], rows):
        raise ValueError("Generation plan drift")
    smoke = read(root / "smoke.json")
    items = read(root / "selection.json")["items"]
    if smoke != dict(plan=seal["plan.json"], items=[items[j] for j in plan["smoke"]]):
        raise ValueError("Smoke changed")
    proxies = bank.load()
    for i, (t, row) in enumerate(zip(items, rows, strict=True)):
        folder = c.local(c.IMAGES / run / f"{i:04}")
        if t != verify_row(folder, row, i, seal["plan.json"], mode, proxies):
            raise ValueError(f"Trace changed at {i}")
    return plan, items


def preview(root, rows, items, arms):
    panel = Image.new("RGB", (256 * (2 + len(arms)), 256 * len(items)))
    for i, item in enumerate(items):
        r = rows[item["index"]]
        panel.paste(Image.fromarray(direct.canvas(r)[0]), (0, 256 * i))
        for j, v in enumerate([r["Dplus"], *(item[key] for key in arms)]):
            panel.paste(Image.fromarray(load_png(v["png"], v["sha256"])), (256 * (j + 1), 256 * i))
    panel.save(root / "preview.jpg", quality=96, subsampling=0)


def run(args):
    _, all_rows = sources.rows()
    rows = all_rows[384:] if args.prior else all_rows[:384]
    plan = plan_for(args.mode, args.model, args.prior, rows)
    root, out = c.local(c.BASE / args.run), c.local(c.IMAGES / args.run)
    smoke = args.stage == "smoke"
    if smoke and not root.exists():
        root.mkdir(parents=True, exist_ok=False)
        out.mkdir(parents=True, exist_ok=False)
        write(root / "plan.json", plan)
    lock = (root / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
    if (root / "frozen.json").exists() or read(root / "plan.json") != plan:
        raise ValueError("Sealed experiment or inputs changed")
    sha = digest(root / "plan.json")
    if smoke:
        if (root / "smoke.json").exists():
            raise FileExistsError("Smoke complete")
        order = plan["smoke"]
    else:
        first = read(root / "smoke.json")
        if first["plan"] != sha or [t["index"] for t in first["items"]] != plan["smoke"]:
            raise ValueError("Wrong smoke")
        order = range(len(rows))
    pipe = pipeline.Pipeline(
        args.model, learned=args.mode == "scout", refined=args.mode == "refined"
    )
    if pipe.audit["sha256"]["best.pt"] != plan["recipe"]["dependency"]["best"]:
        raise ValueError("Unbound checkpoint")
    print("Plan", sha, args.mode, "actions", plan["arms"])
    records = []
    tick = time.perf_counter()
    with MediaPipeFaceLandmarker(DETECTOR) as detector, ThreadPoolExecutor(max_workers=4) as pool:
        for j, i in enumerate(order):
            row = rows[i]
            path = c.local(out / f"{i:04}")
            if not path.exists():
                data = pipe.run(source(row), row["full_index"], args.mode, detector, pool)
                save_row(out, i, row, sha, data, pool)
            t = verify_row(path, row, i, sha, args.mode, pipe.bank)
            records.append(t)
            if smoke or not j % 16:
                print(i, t["choices"], t["attempted"], t["adapted"], round(t["seconds"], 3),
                      round(t["peak_bytes"] / 2**20), round(time.perf_counter() - tick, 1))
    if smoke:
        preview(root, rows, records, plan["arms"])
        write(root / "smoke.json", dict(plan=sha, items=records))
        return
    if first["items"] != [records[i] for i in plan["smoke"]]:
        raise ValueError("Smoke drift")
    write(root / "selection.json", dict(items=records))
    write(root / "frozen.json", {k: digest(root / k) for k in SEALS})
    print("Sealed", len(records), digest(root / "frozen.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["smoke", "rest"])
    ap.add_argument("run", type=c.name)
    ap.add_argument("mode", choices=ARMS)
    ap.add_argument("--model", type=c.name, default="dpp_main")
    ap.add_argument("--prior", type=c.name)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    run(ap.parse_args())
