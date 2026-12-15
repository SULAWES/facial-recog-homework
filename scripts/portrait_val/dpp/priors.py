"""Collect independent pre-render predictors and D0 outcomes on the fixed Train cache."""

import argparse
import fcntl
import time

from ..anon import contract as c

if __name__ == "__main__":
    c.protect(training=True)

import cv2
import numpy as np
import torch

from facial_recog.models.anonymizer.cgan import AuxiliaryFaceEncoder
from facial_recog.preprocessing.face_geometry import load_geometry, source_to_canvas_points

from ..anon import auxiliary, cache, fusion, pool, train
from ..protocol import LOCK, check, digest, read, write
from . import bank, targets

DATABASE = "dpp_train"
TARGET = "feedback_v2"
SOURCE_SEAL = "8c81d99b25a73a0be48f5f9ff5043468ff69b2d79b21c0bfa6daa708970fafe5"
TARGET_SEAL = "9bbd9b87c1aec9d10c824c69aeb50bde850e3a4f86f38c650912a6fe1b1b1731"


def binding():
    root = c.DATA / DATABASE
    check(root / cache.FOLDER / "complete.json", SOURCE_SEAL)
    check(root / TARGET / "complete.json", TARGET_SEAL)
    return dict(
        cache=SOURCE_SEAL, feedback=TARGET_SEAL, code=digest(__file__),
        pool=digest(root / "pool.json"), bank=digest(c.DATA / bank.DEFAULT / "complete.json"),
        assets=digest(LOCK),
    )


def descriptors(shape, rotation, exp, action, au, prob):
    return np.concatenate(
        [v.reshape(len(v), -1) for v in (shape, rotation, exp, action, au, prob)], axis=1,
    )


def affinities(features, reference):
    if features.shape[1:] != reference.shape[1:] or reference.shape[:2] != (64, 2):
        raise ValueError("Invalid pre-render identity dimensions")
    return np.stack([features[:, i] @ reference[:, i].T for i in range(2)], axis=2)


def costs(raw, extra):
    """Independent movement loss and donor detail gap. No historical winner required."""
    v = raw["logits"].softmax(1).numpy()
    q = raw["initial_logits"].softmax(1).numpy()
    js = np.sqrt(np.maximum(0, auxiliary.js(q, v)) / 0.08)
    au = (raw["initial_au"] - raw["au"]).abs().mean(1).numpy() / 0.025
    delta = extra["visible"] * (extra["action"] - extra["draft_action"]).abs()
    active = raw["alpha"] > 0
    gap = ((255.0 - raw["mix"]) * active).sum((1, 2)) / (255 * active.float().sum((1, 2)))
    return np.column_stack([js, au, delta.mean(1).numpy() / 0.04, gap.numpy() / 0.1])


def measure(records, raw, extra, reference, small, casia):
    if raw["proxy"].tolist() != [t["proxy"] for t in records]:
        raise ValueError("Incorrect donor")
    before, after = [], []
    for i, r in enumerate(records):
        path = pool.geom_path(r["path"])
        check(path, r["signature"][-64:])
        geom = load_geometry(path)
        five = source_to_canvas_points(geom.five_points, geom)
        before.append(small(raw["src"][i].numpy(), five))
        after.append(small(raw["base"][i].numpy(), five))
    inputs = np.stack([np.stack(before), raw["id"].numpy()], axis=1)
    out = casia(fusion.pixels(raw["base"]), raw["theta"]).numpy()
    outputs = np.stack([np.stack(after), out], axis=1)
    fixed = (inputs * outputs).sum(-1)
    affinity = affinities(inputs, reference)
    src = descriptors(
        raw["shape"].numpy(), raw["rotation"].numpy(), raw["exp"].numpy(),
        extra["action"].numpy(), raw["au"].numpy(), extra["vit7"].numpy(),
    )
    return dict(
        src=torch.from_numpy(src), proxy=raw["proxy"], affinity=torch.from_numpy(affinity),
        fixed=torch.from_numpy(fixed), utility=torch.from_numpy(costs(raw, extra)),
    )


@torch.inference_mode()
def collect(name):
    root, plan = cache.inputs(DATABASE)
    if (plan["train"], plan["internal"]) != (25332, 768):
        raise ValueError("Wrong split")
    cfg = binding()
    folder, extra = root / cache.FOLDER, root / TARGET
    spec, target_spec = read(folder / "complete.json"), read(extra / "complete.json")
    dest = c.local(c.DATA / name)
    dest.mkdir(exist_ok=True)
    lock = (dest / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
    if (dest / "complete.json").exists():
        raise FileExistsError("Prior features already sealed")
    if not (dest / "config.json").exists():
        write(dest / "config.json", cfg)
    if read(dest / "config.json") != cfg:
        raise ValueError("Feature collection changed")
    for file, sha in read(LOCK)["files"].items():
        if file.endswith("casia-webface.pt"):
            check(file, sha)
    small = auxiliary.Buffalo()
    casia = AuxiliaryFaceEncoder().requires_grad_(False).eval()
    data = bank.load()["identity"][:, :2]
    parts = []
    start = time.perf_counter()
    for j, part in enumerate(spec["parts"]):
        i = part["start"]
        output = dest / f"{i:05}.pt"
        entry = dest / f"{i:05}.json"
        if not entry.exists():
            tick = time.perf_counter()
            if cache.read_part(folder, i, spec["config"]) != part:
                raise ValueError("Base data drift")
            rec = targets.verify_part(extra, i, part, target_spec["config"])
            if rec != target_spec["parts"][j]:
                raise ValueError("Feedback drift")
            raw, aux = train.load(folder / output.name), train.load(extra / output.name)
            block = measure(plan["items"][i:i + part["n"]], raw, aux, data, small, casia)
            if any(not x.isfinite().all() or len(x) != part["n"] for x in block.values()):
                raise ValueError("Invalid predictors")
            cache.atomic_save(output, block)
            write(entry, dict(
                start=i, n=part["n"], sha256=digest(output), seconds=time.perf_counter() - tick
            ))
        note = read(entry)
        check(output, note["sha256"])
        if note["start"] != i or note["n"] != part["n"]:
            raise ValueError("Bad prior shard")
        parts.append(note)
        if not j % 16:
            print(i + part["n"], 26100, round(time.perf_counter() - start, 1))
    write(dest / "complete.json", dict(
        config=cfg, parts=parts, seconds=sum(t["seconds"] for t in parts),
    ))
    print("Sealed pre-render features", digest(dest / "complete.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", type=c.name)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    collect(ap.parse_args().name)
