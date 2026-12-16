"""Limit ScoutOld to the same sixteen-person draw as D+. No evaluation access."""

import argparse
import fcntl
import os
from concurrent.futures import ThreadPoolExecutor

from ..anon import contract as c

if __name__ == "__main__":
    c.protect()

import cv2
import numpy as np
import torch
from PIL import Image

from facial_recog.preprocessing.face_geometry import MediaPipeFaceLandmarker

from ..anon import partners
from ..protocol import check, digest, load_png, read, write
from ..subset384 import DETECTOR
from . import bank, cascade, generate, graph_latency, pipeline, rank, sources

ARM = "Draw16"
GATE = dict(basic=7, same_below=0.08)


def restrict(prior, index):
    """Keep all 64 scores for normalization. Exclude everyone outside the original draw."""
    scores = np.array(prior, dtype=float, copy=True)
    if scores.shape != (64,) or not np.isfinite(scores).all():
        raise ValueError("Wrong Scout prior")
    allowed = partners.partners(index)
    if len(set(allowed)) != 16 or len(allowed) != 16 or not set(allowed) <= set(range(64)):
        raise ValueError("Wrong original draw")
    # Maximum diversity penalty is 1.4 + 0.25 for the normalized bank vectors.
    outside = np.ones(64, bool)
    outside[allowed] = False
    scores[outside] = scores[allowed].max() + 4
    return scores


class Draw16(pipeline.Pipeline):
    def driver(self, sample, mode, workers):
        driver = super().driver(sample, mode, workers)
        sample["unrestricted"].extend(driver["prior"])
        masked = restrict(driver["prior"], sample["draw_index"])
        driver["prior"] = masked.tolist()
        driver["shortlist"] = rank.ordered(self.bank, masked)
        if not set(driver["shortlist"]) <= set(partners.partners(sample["draw_index"])):
            raise ValueError("Partner outside the original draw")
        return driver

    def run(self, src, index, mode, detector, workers):
        if mode != "scout" or type(index) is not int or not 0 <= index < 2604:
            raise ValueError("Expected Scout with the full Val index")
        sample = dict(src, draw_index=index, unrestricted=[])
        out = super().run(sample, index, mode, detector, workers)
        out[-1]["unrestricted"] = sample["unrestricted"]
        return out


def plan_for(rows, prior):
    recipe = dict(
        scout=generate.recipe("scout", "dpp_main"), graph=digest(graph_latency.__file__),
        chooser=digest(cascade.__file__), code=digest(__file__), gate=GATE,
    )
    parent = None
    if prior:
        path = c.local(c.BASE / c.name(prior))
        parent = digest(path / "frozen.json")
        check(path / "plan.json", read(path / "frozen.json")["plan.json"])
        old = read(path / "plan.json")
        if old["recipe"] != recipe or old["n"] != 384 or old["prior"] is not None:
            raise ValueError("Different development run")
    if len(rows) != (2220 if prior else 384):
        raise ValueError("Wrong sample size")
    return dict(
        split="val", n=len(rows), recipe=recipe, prior=parent, prior_run=prior, arms=[ARM],
        order=[[r["input"], r["full_index"]] for r in rows],
        smoke=list(range(6)) if prior else generate.SMOKE,
    )


def choose(t):
    """The masked Scout trace controls expansion. The old rule ranks only its finalists."""
    i = t["full_index"]
    masked = restrict(t["unrestricted"], i)
    if (not np.array_equal(masked, t["prior"])
            or not set(t["shortlist"]) <= set(partners.partners(i))):
        raise ValueError("Unmatched Scout draw")
    slot, _ = cascade.request(t["proposals"])
    item = dict(t)
    item["scout_slot"] = item["choices"]["Scout"]
    item["choices"] = {ARM: slot}
    item[ARM] = generate.selected(t, slot, ARM)
    del item["Scout"]
    return item


def verify(run, i, row, token, proxies):
    folder = c.local(c.IMAGES / run / f"{i:04}")
    item = choose(generate.verify_row(folder, row, i, token, "scout", proxies))
    f = item[ARM]
    im = load_png(f["png"], f["sha256"])
    src = generate.source(row)["src"]
    with Image.open(item["mask"]["png"]) as pic:
        outside = np.asarray(pic) == 0
    np.testing.assert_array_equal(im[outside], src[outside])
    return item


def reopen(run, all_rows):
    root = c.local(c.BASE / c.name(run))
    seal = read(root / "frozen.json")
    if set(seal) != set(generate.SEALS):
        raise ValueError("Incomplete seals")
    for key, sha in seal.items():
        check(root / key, sha)
    plan = read(root / "plan.json")
    rows = all_rows[384:] if plan["prior"] else all_rows[:384]
    if plan != plan_for(rows, plan["prior_run"]):
        raise ValueError("Plan changed")
    token = seal["plan.json"]
    bank_data = bank.load()
    items = read(root / "selection.json")["items"]
    for i, (row, item) in enumerate(zip(rows, items, strict=True)):
        if verify(run, i, row, token, bank_data) != item:
            raise ValueError("Winner verification failed")
    if read(root / "smoke.json") != dict(plan=token, items=[items[i] for i in plan["smoke"]]):
        raise ValueError("Unmatched smoke")
    return plan, items


def run(args):
    os.umask(0o077)
    _, all_rows = sources.rows()
    rows = all_rows[384:] if args.prior else all_rows[:384]
    plan = plan_for(rows, args.prior)
    root, out = [c.local(p / args.run) for p in (c.BASE, c.IMAGES)]
    smoke = args.stage == "smoke"
    if smoke and not root.exists():
        root.mkdir(exist_ok=False)
        out.mkdir(exist_ok=False)
        write(root / "plan.json", plan)
    with (root / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root / "frozen.json").exists() or read(root / "plan.json") != plan:
            raise ValueError("Wrong plan or already sealed")
        token = digest(root / "plan.json")
        if smoke:
            if (root / "smoke.json").exists():
                raise FileExistsError("Smoke already completed")
            order = plan["smoke"]
        else:
            prior = read(root / "smoke.json")
            if prior["plan"] != token or [t["index"] for t in prior["items"]] != plan["smoke"]:
                raise ValueError("Wrong smoke")
            order = range(len(rows))
        engine = Draw16("dpp_main", learned=True)
        if engine.audit["sha256"]["best.pt"] != plan["recipe"]["scout"]["dependency"]["best"]:
            raise ValueError("Unbound checkpoint")
        graph_latency.accelerate(engine)
        items = []
        with (MediaPipeFaceLandmarker(DETECTOR) as detector,
              ThreadPoolExecutor(max_workers=4) as pool):
            for i in order:
                row = rows[i]
                folder = c.local(out / f"{i:04}")
                if not folder.exists():
                    data = engine.run(generate.source(row), row["full_index"], "scout",
                                      detector, pool)
                    generate.save_row(out, i, row, token, data, pool)
                items.append(verify(args.run, i, row, token, engine.bank))
                if not len(items) % 32:
                    print("Rendered", len(items), len(rows))
        if smoke:
            generate.preview(root, rows, items, [ARM])
            write(root / "smoke.json", dict(plan=token, items=items))
            return
        if [items[i] for i in plan["smoke"]] != prior["items"]:
            raise ValueError("Smoke drift")
        write(root / "selection.json", dict(items=items))
        write(root / "frozen.json", {k: digest(root / k) for k in generate.SEALS})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("smoke", "rest"))
    ap.add_argument("run", type=c.name)
    ap.add_argument("--prior", type=c.name)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    run(ap.parse_args())
