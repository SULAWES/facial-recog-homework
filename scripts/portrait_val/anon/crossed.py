"""A frozen 2x2 control for D+ on the 384 development images only.

Replay the exact 16 proposals with zero residual. Cross the winners of the
two auxiliary selections with the two renderers. Never read a formal score.
"""

import argparse
import fcntl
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
from ..protocol import digest, load_png, read, write
from ..subset384 import DETECTOR
from . import bplus, partners, plus, propose, render

ARMS = ["ZeroRank", "ZeroGiven", "AdaptGiven"]


class Disabled:
    """Bypass only the learned delta while retaining its normalization check."""

    def __init__(self, model):
        self.relative = model.relative

    def __call__(self, condition):
        return condition.new_zeros((len(condition), 21, 3), dtype=torch.float32)


class Control(propose.Pipeline):
    def __init__(self, model, votes):
        super().__init__(model, votes)
        self.model = Disabled(self.model)

    def candidates(self, *args):
        images, frozen, alpha, entries, donor = super().candidates(*args)
        # Compare both batch leaders to the independently composed initial frame.
        diff = np.abs(images[0].astype(np.int16) - frozen)
        entries[0]["replay"] = dict(max=int(diff.max()), mean=float(diff.mean()))
        return images, frozen, alpha, entries, donor


def bridge(zero, learned):
    """Publish two independent winners and the two crossed outputs without re-ranking."""
    shared = ("index", "full_index", "input", "A", "five", "box", "source_geometry_digest")
    if any(zero[k] != learned[k] for k in shared):
        raise ValueError("Mismatched source, geometry or A proxy")
    if zero["mask"]["sha256"] != learned["mask"]["sha256"]:
        raise ValueError("Support changed")
    for record in (zero, learned):
        if partners.choose(record["proposals"], record["full_index"]) != record["choice"]:
            raise ValueError("Changed auxiliary winner")
        item = record["proposals"][record["choice"]["slot"]]
        if any(item[k] != record["Dplus"][k] for k in ("sha256", "png")):
            raise ValueError("Unbound winner")
    z, a = zero["proposals"], learned["proposals"]
    for u, v in zip(z, a, strict=True):
        if u["rms"] != 0:
            raise ValueError("Residual still active")
        if any(u[k] != v[k] for k in ("proxy", "map_fallback", "scale", "shift", "matrix")):
            raise ValueError("Proxy or initial registration changed")
    replay = [z[i]["replay"] for i in range(0, partners.SIZE, propose.BATCH)]
    if any(t["max"] > 1 or not 0 <= t["mean"] < 0.01 for t in replay):
        raise ValueError("Zero path disagrees with the frozen initial frame")
    winners = [t["Dplus"] for t in (zero, learned)]

    def crossed(item):
        # Both complete rankings are available. Do not report a single-proxy latency.
        return dict(
            png=item["png"],
            sha256=item["sha256"],
            seconds=sum(t["seconds"] for t in winners),
            peak_bytes=max(t["peak_bytes"] for t in winners),
        )

    i, j = zero["choice"]["slot"], learned["choice"]["slot"]
    return dict(
        **{k: zero[k] for k in shared},
        mask=zero["mask"],
        zero_slot=i,
        learned_slot=j,
        zero_proxy=z[i]["proxy"],
        learned_proxy=a[j]["proxy"],
        replay=replay,
        ZeroRank=zero["Dplus"],
        ZeroGiven=crossed(z[j]),
        AdaptGiven=crossed(a[i]),
    )


def protocol(prior, rows):
    parent, items = c.sealed(prior, rows)
    recipe = parent["recipe"]
    args = argparse.Namespace(model=recipe["model"], votes=recipe["auxiliary"], prior=None)
    if parent != plus.plan_for(args, rows):
        raise ValueError("Expected the exact locked D+ development recipe")
    base = c.BASE / prior
    return (
        dict(
            parent=prior,
            frozen=digest(base / "frozen.json"),
            original=digest(base / "plan.json"),
            code=digest(__file__),
            arms=ARMS,
            split="val",
            n=len(rows),
            smoke=parent["smoke"],
            recipe=recipe,
        ),
        items,
    )


def bind(run, prior, row, ref, i, plan, sha):
    before = c.local(c.IMAGES / prior / f"{i:04}")
    if plus.verify_row(before, row, i, plan["original"]) != ref:
        raise ValueError("Archived learned candidates changed")
    folder = c.local(c.IMAGES / run / f"{i:04}")
    zero = plus.verify_row(folder, row, i, sha)
    return dict(**bridge(zero, ref), trace=digest(folder / "trace.json"))


def preview(root, rows, records, previous):
    titles = ["Source", "Off / Off pick", "On / Off pick", "Off / On pick", "On / On pick"]
    for start in range(0, len(records), 6):
        lines = []
        for item in records[start : start + 6]:
            i = item["index"]
            refs = [item["ZeroRank"], item["AdaptGiven"], item["ZeroGiven"], previous[i]["Dplus"]]
            panels = [load_png(r["png"], r["sha256"]) for r in refs]
            lines.append((i, [direct.canvas(rows[i])[0], *panels]))
        bplus.panel(root / f"inspect_{start:02}.jpg", lines, titles)


def run(stage, key, prior):
    root = c.local(c.BASE / key)
    out = c.local(c.IMAGES / key)
    _, _, rows = direct.inputs()
    plan, previous = protocol(prior, rows)
    path = root / "plan.json"
    if stage == "plan":
        if out.exists():
            raise FileExistsError(out)
        root.mkdir(exist_ok=False)
        out.mkdir(exist_ok=False)
        write(path, plan)
        print("Locked development ablation", digest(path))
        return
    if read(path) != plan:
        raise ValueError("Changed ablation protocol")
    sha = digest(path)
    lock = (root / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
    if stage == "audit":
        _, items = c.sealed(key, rows)
        for i, row in enumerate(rows):
            if bind(key, prior, row, previous[i], i, plan, sha) != items[i]:
                raise ValueError("Crossed output changed")
        tests = [r for t in items for r in t["replay"]]
        same = sum(t["zero_slot"] == t["learned_slot"] for t in items)
        print("Rebound", len(items), "crosses. Equal picks", same)
        print(
            "Replay", len(tests), "maximum", max(t["max"] for t in tests),
            "mean", np.mean([t["mean"] for t in tests]),
        )
        return
    smoke = stage == "smoke"
    if (root / "frozen.json").exists() or (root / "smoke.json").exists() != (stage == "rest"):
        raise ValueError("Wrong stage or already sealed")
    recipe = plan["recipe"]
    pipe = Control(recipe["model"], recipe["auxiliary"])
    if pipe.audit["sha256"]["best.pt"] != recipe["best"]:
        raise ValueError("Wrong parent model")
    sequence = plan["smoke"] if smoke else range(len(rows))
    items = []
    start = time.perf_counter()
    with MediaPipeFaceLandmarker(DETECTOR) as detector, ThreadPoolExecutor(max_workers=4) as pool:
        for i in sequence:
            row = rows[i]
            if not (out / f"{i:04}").exists():
                data = pipe.run(render.source(row), row, detector, pool)
                plus.save_row(out, i, row, sha, data, pool)
            item = bind(key, prior, row, previous[i], i, plan, sha)
            items.append(item)
            if smoke or i % 16 == 0:
                elapsed = round(time.perf_counter() - start, 1)
                print(i, item["zero_slot"], item["learned_slot"], elapsed, flush=True)
    if smoke:
        preview(root, rows, items, previous)
        write(root / "smoke.json", dict(plan=sha, items=items))
        return
    if read(root / "smoke.json") != dict(plan=sha, items=[items[i] for i in plan["smoke"]]):
        raise ValueError("Inspection rows changed")
    c.check_selection(rows, items, ARMS)
    write(root / "selection.json", dict(items=items))
    names = ("plan.json", "smoke.json", "selection.json")
    write(root / "frozen.json", {k: digest(root / k) for k in names})
    print("Sealed", len(items), digest(root / "frozen.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "smoke", "rest", "audit"))
    parser.add_argument("key", type=c.name)
    parser.add_argument("--prior", type=c.name, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    run(args.stage, args.key, args.prior)
