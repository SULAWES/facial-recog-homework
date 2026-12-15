"""Prospective extension of Scout. One same-identity eye correction, no new proxies."""

import argparse
import fcntl
import io
import tempfile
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
from ..anon import four
from ..protocol import check, digest, load_png, read, write
from ..subset384 import DETECTOR
from . import correction, generate, graph_latency, latency, pipeline, rank, sources

ARMS = ("Scout", "ScoutEye")


def choose(items, slot, size):
    """Same gates as rank.corrected, generalized to a two- or four-finalist shortlist."""
    if size not in (2, 4) or not 0 <= slot < size:
        raise ValueError("Invalid shortlist")
    old = items[slot]
    if len(items) != size + int(rank.retry(old)):
        raise ValueError("Unexpected retry budget")
    if len(items) == size:
        return slot
    new = items[-1]
    if (old["proxy"] != new["proxy"] or old["matrix"] != new["matrix"]
            or new["scores"] != rank.independent_cost(new)):
        raise ValueError("Invalid refinement binding")
    a, b = old["scores"], new["scores"]
    x, y = old["local"], new["local"]
    ok = (
        new["independent"]["tracked"] and not new["independent"]["fallback"]
        and y["presence"] >= 0.75 and y["eye_gap"] <= x["eye_gap"] + 0.05
        and y["error"] <= 0.94 * x["error"] and b["risk"] <= a["risk"] + 0.12
        and b["quality"] <= a["quality"] + 0.08
        and b["expression"] <= a["expression"] + 0.05
        and b["Balanced"] <= a["Balanced"] + 0.16
    )
    return size if ok else slot


class ScoutEye(pipeline.Pipeline):
    """Record which batch the winner came from, including adaptive expansions."""

    def adapt(self, src, driver, pack, slots, workers, delta=None):
        if delta is None:
            self.packs.append((driver, pack, slots))
        return super().adapt(src, driver, pack, slots, workers, delta)

    @torch.no_grad()
    def render(self, src, index, detector, workers):
        self.packs = []
        data = self.run(src, index, "scout", detector, workers)
        start = time.perf_counter()
        images, layers, mixes, alpha, meta = data
        slot = meta["choices"]["Scout"]
        n = len(images)
        if len(self.packs) * 2 != n:
            raise ValueError("Unknown number of finalists")
        if rank.retry(meta["proposals"][slot]):
            k, offset = divmod(slot, 2)
            driver, pack, slots = self.packs[k]
            batch = pipeline.subset(pack[0], slots)
            # Recreate the exact two-row MLP output. No repeated draft or base decode.
            delta = self.model.residual(batch, self.engine.proxy(batch["proxy"]))
            expanded = torch.zeros_like(pack[0]["exp"])
            expanded[slots] = delta
            payload = (pack, expanded)
            y, layer, mix, support, trace = self.redecode(
                src, driver, payload, slots[offset], images[slot], workers
            )
            if (not np.array_equal(alpha, support)
                    or not np.array_equal(y[0][alpha == 0], src["src"][alpha == 0])):
                raise ValueError("Changed background")
            self.assess(src, driver, y, layer, trace, detector, workers)
            images.extend(y)
            layers.extend(layer)
            mixes.extend(mix)
            meta["proposals"].extend(trace)
        self.packs.clear()
        meta["choices"]["ScoutEye"] = choose(meta["proposals"], slot, n)
        torch.cuda.synchronize()
        meta.update(
            mode="scout_eye", adapted=len(images), base_seconds=meta["seconds"],
            seconds=meta["seconds"] + (time.perf_counter() - start),
            peak_bytes=torch.cuda.max_memory_allocated(),
        )
        return data


def binding(parent, prior, rows):
    plan, reference = generate.reopen(parent, rows)
    recipe = plan["recipe"]
    if (recipe["mode"] != "scout" or recipe["model"] != "dpp_main"
            or bool(prior) != bool(plan["prior"])):
        raise ValueError("Expected the locked Scout path")
    files = (graph_latency.__file__, correction.__file__, latency.__file__, __file__)
    bound = dict(
        mode="scout_eye", base=recipe, code=[digest(f) for f in files],
        response=digest(pipeline.EYE_CONTROL / "complete.json"),
    )
    previous = None
    if prior:
        root = c.local(c.BASE / prior)
        seal = read(root / "frozen.json")
        check(root / "plan.json", seal["plan.json"])
        before = read(root / "plan.json")
        if (before["prior"] or before["parent_sha256"] != plan["prior"]
                or before["recipe"] != bound or before["parent"] != plan["prior_run"]):
            raise ValueError("Changed ScoutEye rule since development")
        previous = digest(root / "frozen.json")
    return dict(
        n=plan["n"], order=plan["order"], split="val", smoke=plan["smoke"], arms=list(ARMS),
        recipe=bound, parent=parent, parent_sha256=digest(c.BASE / parent / "frozen.json"),
        prior=previous, prior_run=prior,
    ), reference


def check_parent(meta, old, images, mask):
    """Only after both choices and both clocks. The locked parent must be reproduced."""
    size = old["adapted"]
    if (meta["choices"]["Scout"] != old["choices"]["Scout"]
            or any(meta[k] != old[k] for k in ("attempted", "expanded", "shortlist"))):
        raise ValueError("Changed primary decision")
    check(old["mask"]["png"], old["mask"]["sha256"])
    with Image.open(old["mask"]["png"]) as im:
        np.testing.assert_array_equal(mask, np.asarray(im))
    for j, candidate in enumerate(old["proposals"]):
        p = meta["proposals"][j]
        if any(p[k] != candidate[k] for k in ("proxy", "matrix", "scores", "local")):
            raise ValueError("Changed parent candidate or independent cost")
        np.testing.assert_array_equal(images[j], load_png(candidate["png"], candidate["sha256"]))
    if meta["adapted"] not in (size, size + 1):
        raise ValueError("Another identity was introduced")


def run_once(pipe, row, detector, workers):
    start = time.perf_counter()
    result = pipe.render(generate.source(row), row["full_index"], detector, workers)
    images, _, _, _, meta = result
    winner = meta["choices"]["ScoutEye"]
    Image.fromarray(images[winner]).save(io.BytesIO(), "PNG")
    meta["io_seconds"] = time.perf_counter() - start
    return result


def save(dest, sha, old, data):
    images, layers, mixes, alpha, meta = data
    check_parent(meta, old, images, alpha)
    folder = c.local(dest / f'{old["index"]:04}')
    temp = Path(tempfile.mkdtemp(dir=dest, prefix=".staging_"))
    temp = c.local(temp.resolve().relative_to(Path.cwd()))

    def image(file, array):
        obj = direct.save(temp / file, Image.fromarray(array))
        obj["png"] = str(folder / file)
        return obj

    size = old["adapted"]
    parts = list(old["proposals"])
    if meta["adapted"] > size:
        parts.append(dict(
            **meta["proposals"][-1], **image("extra.png", images[-1]),
            layer=image("layer.png", layers[-1]), mix=image("mix.png", mixes[-1]),
        ))
    entry = dict(
        **{k: old[k] for k in (*generate.FIELDS, "mask", "index")}, plan=sha,
        mode=meta["mode"], proposals=parts, choices=meta["choices"],
        **{k: meta[k] for k in ("attempted", "adapted", "expanded", "peak_bytes",
                                "base_seconds", "seconds", "io_seconds")},
    )
    entry["Scout"] = old["Scout"]
    entry["ScoutEye"] = generate.selected(entry, entry["choices"]["ScoutEye"], "ScoutEye")
    write(temp / "trace.json", entry)
    temp.rename(folder)


def verify(folder, sha, old):
    t = read(folder / "trace.json")
    size = old["adapted"]
    first = old["choices"]["Scout"]
    parts = t["proposals"]
    fixed = (*generate.FIELDS, "mask", "index", "Scout", "attempted", "expanded")
    if (t["plan"] != sha or t["mode"] != "scout_eye" or any(t[k] != old[k] for k in fixed)
            or parts[:size] != old["proposals"] or len(parts) != t["adapted"]
            or not 0 < t["base_seconds"] <= t["seconds"] <= t["io_seconds"]
            or t["peak_bytes"] <= 0):
        raise ValueError("Corrupted staged record")
    winner = choose(parts, first, size)
    if (t["choices"] != dict(Scout=first, ScoutEye=winner)
            or t["ScoutEye"] != generate.selected(t, winner, "ScoutEye")):
        raise ValueError("Changed final decision")
    if len(parts) > size:
        last = parts[-1]
        for item, name in [(last, "extra"), (last["layer"], "layer"), (last["mix"], "mix")]:
            if item["png"] != str(c.local(folder / f"{name}.png")):
                raise ValueError("Unbound output")
            check(item["png"], item["sha256"])
        y = load_png(last["png"], last["sha256"])
        x = load_png(parts[first]["png"], parts[first]["sha256"])
        with Image.open(t["mask"]["png"]) as im:
            outside = np.asarray(im) == 0
        np.testing.assert_array_equal(x[outside], y[outside])
    return t


def reopen(name, rows):
    root = c.local(c.BASE / name)
    dest = c.local(c.IMAGES / name)
    records = four.rows(name)
    plan = read(root / "plan.json")
    expected, reference = binding(plan["parent"], plan["prior_run"], rows)
    sha = digest(root / "plan.json")
    if (plan != expected or read(root / "smoke.json") !=
            dict(plan=sha, items=[records[i] for i in plan["smoke"]])):
        raise ValueError("Sealed eye extension changed")
    for i, (t, base) in enumerate(zip(records, reference, strict=True)):
        if verify(c.local(dest / f"{i:04}"), sha, base) != t:
            raise ValueError("Unverified output")
    return plan, records


def run(args):
    _, rows = sources.rows()
    smoke, timed = args.stage == "smoke", args.stage == "latency"
    if timed:
        plan, archive = reopen(args.run, rows)
        if plan["n"] != 384:
            raise ValueError("Timing requires the frozen development set")
        reference = four.rows(plan["parent"])
    else:
        plan, reference = binding(args.parent, args.prior, rows)
    here = c.local(c.BASE / args.run)
    dest = c.local(c.IMAGES / args.run)
    if timed:
        out = c.local(c.BASE / args.timing)
        out.mkdir(exist_ok=False)
    elif smoke and not here.exists():
        here.mkdir(exist_ok=False)
        dest.mkdir(exist_ok=False)
        write(here / "plan.json", plan)
    lock = (here / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
    if read(here / "plan.json") != plan or (not timed and (here / "frozen.json").exists()):
        raise ValueError("Plan drift or already sealed")
    if not timed and smoke == (here / "smoke.json").is_file():
        raise ValueError("Unexpected smoke status")
    sha = digest(here / "plan.json")
    src = rows[384:] if plan["prior"] else rows[:384]
    start = time.perf_counter()
    pipe = ScoutEye("dpp_main", learned=True, refined=True)
    graphs = graph_latency.accelerate(pipe)
    init = time.perf_counter() - start
    tests = direct.RANDOM if timed else (plan["smoke"] if smoke else range(len(src)))
    records = []
    with MediaPipeFaceLandmarker(DETECTOR) as detector, ThreadPoolExecutor(max_workers=4) as pool:
        # Exercise the extra singleton layouts before the timed interval.
        for i in range(384):
            if i in direct.RANDOM + generate.SMOKE:
                continue
            warm = run_once(pipe, rows[i], detector, pool)
            if len(warm[0]) % 2:
                break
        else:
            raise ValueError("Could not exercise the correction path")
        for graph in graphs.values():
            graph.locked = True
        warmup = time.perf_counter() - start - init
        print("Load and warmup", init, warmup, "last control", i)
        for i in tests:
            folder = c.local(dest / f"{i:04}")
            if timed or not folder.exists():
                data = run_once(pipe, src[i], detector, pool)
                if not timed:
                    save(dest, sha, reference[i], data)
            if timed:
                t = data[-1]
                check_parent(t, reference[i], data[0], data[3])
                prev = archive[i]
                if prev["choices"] != t["choices"] or prev["adapted"] != t["adapted"]:
                    raise ValueError("Changed eye decision")
                for j, old in enumerate(prev["proposals"]):
                    np.testing.assert_array_equal(data[0][j], load_png(old["png"], old["sha256"]))
                records.append(dict(
                    ms=1000 * t["seconds"], io_ms=1000 * t["io_seconds"], same_slot=True,
                    same_result=True, same_candidates=t["adapted"],
                    **{k: t[k] for k in ("attempted", "expanded", "adapted", "peak_bytes")},
                ))
            else:
                records.append(verify(folder, sha, reference[i]))
            if smoke or len(records) % 64 == 0:
                print(len(records), len(tests), round(time.perf_counter() - start, 1))
    if timed:
        summary = latency.stats(records)
        write(out / "latency.json", dict(
            summary=dict(ScoutEye=summary), load_s=init, warmup_s=warmup, rows=records,
            code=digest(__file__), archive=digest(here / "frozen.json"), indices=tests,
        ))
        print(summary)
        return
    if smoke:
        generate.preview(here, src, records, list(ARMS))
        write(here / "smoke.json", dict(plan=sha, items=records))
        return
    if read(here / "smoke.json") != dict(plan=sha, items=[records[i] for i in plan["smoke"]]):
        raise ValueError("Smoke drift")
    write(here / "selection.json", dict(items=records))
    write(here / "frozen.json", {k: digest(here / k) for k in generate.SEALS})
    print("Sealed", len(records), digest(here / "frozen.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["smoke", "rest", "latency"])
    ap.add_argument("run", type=c.name)
    ap.add_argument("--parent", type=c.name)
    ap.add_argument("--prior", type=c.name)
    ap.add_argument("--timing", type=c.name)
    args = ap.parse_args()
    if (args.stage == "latency") != bool(args.timing) or (
        args.stage == "latency" and (args.parent or args.prior)
    ) or (args.stage != "latency" and not args.parent):
        ap.error("Use --parent for rendering and --timing for rerender timing only.")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    run(args)
