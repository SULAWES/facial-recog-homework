"""Resumable generation of fixed uncorrected drives, masks and teacher targets on Train."""

import argparse
import fcntl
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import contract as c

if __name__ == "__main__":
    c.protect(training=True)

import cv2
import numpy as np
import torch
from torch.utils.data import default_collate

from facial_recog.datasets.anonymizer import affine_theta_from_five_points
from facial_recog.preprocessing.au import libreface_alignment_quad
from facial_recog.preprocessing.face_geometry import (
    MediaPipeFaceLandmarker,
    source_to_canvas_points,
)

from ..direct_composite import SHA, FaceParser
from ..protocol import FIXED, LOCK, check, digest, read, write
from ..selector import signals
from ..subset384 import DETECTOR
from . import fusion, motion, pool, teachers

CHUNK = 64
BATCH = 8
FOLDER = "cache_v2"


def atomic_save(path, data):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("xb") as f:
        torch.save(data, f)
    tmp.replace(path)


def inputs(exp):
    root = c.local(c.DATA / exp)
    plan = read(root / "pool.json")
    if (plan["dataset"], plan["split"], plan["manifest"]) != (
        "celebahq",
        "train",
        pool.MANIFEST_SHA,
    ):
        raise ValueError("Non-Train source")
    check(root / "source.npz", plan["source_sha"])
    valid = set(pool.paths())
    items = plan["items"]
    paths = {r["path"] for r in items}
    if (
        not paths <= valid
        or len(paths) != len(items)
        or len(items) != plan["train"] + plan["internal"]
    ):
        raise ValueError("Missing, repeated or out-of-cohort samples")
    for j, row in enumerate(items):
        expected = "internal" if j < plan["internal"] else "train"
        if row["group"] != expected or not 0 <= row["proxy"] < 64:
            raise ValueError("Mismatched split or partner")
    print("Verified Train", plan["train"], "internal", plan["internal"], "root", root, flush=True)
    return root, plan


def signature(root):
    return dict(
        pool=digest(root / "pool.json"),
        chunk=CHUNK,
        batch=BATCH,
        parser=SHA,
        assets=digest(LOCK),
        code={
            Path(file).name: digest(file)
            for file in (
                __file__,
                motion.__file__,
                teachers.__file__,
                fusion.__file__,
                pool.__file__,
            )
        },
    )


def single(row):
    x, box, g, fingerprint = pool.source(row["path"])
    if fingerprint != row["signature"]:
        raise ValueError("Source file or geometry changed")
    pts = source_to_canvas_points(g.landmarks[:, :2], g)
    five = source_to_canvas_points(g.five_points, g)
    return dict(
        src=x,
        points=pts,
        five=five,
        inner=g.inner_face_mask,
        box=box,
        proxy=row["proxy"],
        shape=signals(pts).astype(np.float32),
        quad=libreface_alignment_quad(pts),
        theta=affine_theta_from_five_points(five, (256, 256), 160),
    )


def stack(rows, keys=None):
    return {k: default_collate([r[k] for r in rows]).cuda() for k in (keys or rows[0].keys())}


def mask(args):
    x, y, labels = args
    return fusion.prepare(x["src"], y, x["inner"], x["points"], x["five"], labels)


def semantic_map(visible):
    """Last resort for collapsed eye alignment on Train, using the face extent."""
    y, x = np.where(visible)
    if len(x) < 12:
        raise ValueError("Insufficient Train support")
    side = max(np.ptp(x) + 1, np.ptp(y) + 1)
    scale = 512 / (2.3 * side)
    cx = (float(x.min()) + float(x.max())) / 2
    cy = (float(y.min()) + float(y.max())) / 2
    return np.asarray(
        [[scale, 0, 255.5 - scale * cx], [0, scale, 255.5 + 512 * 0.125 - scale * cy]],
        dtype=np.float32,
    )


def repair_train(sample, labels, raw, parser):
    """Keep a failed mapping in its original slot. Never called with Val geometry."""
    oval = sample["inner"] >= 128
    visible = fusion.visible_face(labels[0], oval)
    repair = []
    if not visible.any():
        labels[0, oval] = 1
        visible = oval
        repair.append("source_oval")
    matrix = None
    if (labels[1] == 1).sum() < 64 or np.linalg.norm(sample["five"][0] - sample["five"][1]) < 12:
        matrix = torch.as_tensor(semantic_map(visible), device=raw.device)
        image = fusion.quantize(motion.project(raw, matrix[None]))[0]
        labels[1] = parser(sample["src"], image)[1]
        repair.append("semantic_map")
        if not (labels[1] == 1).any():
            labels[1, visible] = 1
            repair.append("donor_support")
    return matrix, repair


@torch.no_grad()
def initial(samples, renderer, teacher, parser, detector, workers, *, rows=None):
    """Compute all feedback from the frozen first pass, never from a corrected prediction."""
    batch = stack(samples, ("box", "proxy", "shape", "quad", "theta"))
    matrices, faces = zip(
        *(motion.source_crop(renderer.lp, s["src"], s["points"]) for s in samples), strict=True
    )
    batch.update(renderer.drive(fusion.pixels(torch.from_numpy(np.stack(faces)).cuda())))
    proxy = renderer.proxy(batch["proxy"])
    base = motion.absolute(batch["exp"], proxy["exp"])
    raw = renderer.decode(batch, proxy, base)
    if rows is None:
        maps = [
            motion.training_map(y, s["five"], m, detector)
            for y, s, m in zip(fusion.quantize(raw), samples, matrices, strict=True)
        ]
    else:
        maps = [
            (motion.locked_map(r, f), False)
            for r, f in zip(rows, proxy["forward"].cpu().numpy(), strict=True)
        ]
    batch["map"] = torch.from_numpy(np.stack([m[0] for m in maps])).cuda()
    portrait = motion.project(raw, batch["map"])
    donor = fusion.quantize(portrait)
    labels = [parser(s["src"], y) for s, y in zip(samples, donor, strict=True)]
    repairs = [[] for _ in samples]
    if rows is None:
        for i, s in enumerate(samples):
            matrix, repairs[i] = repair_train(s, labels[i], raw[i : i + 1], parser)
            if matrix is not None:
                batch["map"][i] = matrix
        if any(repairs):
            portrait = motion.project(raw, batch["map"])
            donor = fusion.quantize(portrait)
    jobs = [workers.submit(mask, (s, y, z)) for s, y, z in zip(samples, donor, labels, strict=True)]
    fixed, audits = zip(*(job.result() for job in jobs), strict=True)
    batch.update(stack(fixed))
    composed = fusion.compose(portrait, batch, "B2")
    batch["base"] = torch.from_numpy(fusion.quantize(composed)).cuda()
    batch.update(teacher(fusion.pixels(batch["src"]), batch))
    initial_targets = teacher(composed, batch, identity=False)
    batch.update({"initial_" + k: v for k, v in initial_targets.items()})
    for audit, (_, fallback), repair in zip(audits, maps, repairs, strict=True):
        audit["map_fallback"] = fallback
        audit["repair"] = repair
    return batch, audits, portrait


def read_part(root, i, plan_sha):
    record = read(root / f"{i:05}.json")
    file = root / f"{i:05}.pt"
    if record["start"] != i or record["config"] != plan_sha:
        raise ValueError("Stale cache shard")
    check(file, record["sha256"])
    return record


def build(exp):
    root, plan = inputs(exp)
    folder = c.local(root / FOLDER)
    folder.mkdir(exist_ok=True)
    lock = (folder / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (folder / "complete.json").exists():
        raise FileExistsError("Already sealed")
    config = signature(root)
    spec = folder / "config.json"
    if not spec.is_file():
        write(spec, config)
    if config != read(spec):
        raise ValueError("Cache inputs changed")
    sha = digest(spec)
    check(DETECTOR, FIXED[Path(DETECTOR)])
    renderer, teacher, parser = motion.Renderer(), teachers.Teachers(), FaceParser()
    parts = []
    start = time.perf_counter()
    items = plan["items"]
    with (
        MediaPipeFaceLandmarker(DETECTOR) as detector,
        ThreadPoolExecutor(max_workers=6) as workers,
    ):
        for i in range(0, len(items), CHUNK):
            part = folder / f"{i:05}.json"
            if part.exists():
                parts.append(read_part(folder, i, sha))
                continue
            tick = time.perf_counter()
            rows = items[i : i + CHUNK]
            samples = list(workers.map(single, rows))
            blocks, audits = [], []
            for j in range(0, len(samples), BATCH):
                batch, notes, _ = initial(
                    samples[j : j + BATCH], renderer, teacher, parser, detector, workers
                )
                blocks.append({k: v.cpu() for k, v in batch.items()})
                audits.extend(notes)
            values = {k: torch.cat([b[k] for b in blocks]) for k in blocks[0]}
            for k, v in values.items():
                if v.is_floating_point() and not torch.isfinite(v).all():
                    raise ValueError(f"Invalid {k} in shard {i}")
            dest = folder / f"{i:05}.pt"
            atomic_save(dest, values)
            data = dict(
                start=i,
                n=len(rows),
                config=sha,
                sha256=digest(dest),
                fallback=sum(a["map_fallback"] for a in audits),
                repairs={str(i + j): a["repair"] for j, a in enumerate(audits) if a["repair"]},
                agreement=int(
                    (
                        values["logits"].argmax(1)
                        == torch.tensor([r["source_class"] for r in rows])
                    ).sum()
                ),
                seconds=time.perf_counter() - tick,
            )
            write(part, data)
            parts.append(data)
            print(
                i + len(rows), len(items), round(time.perf_counter() - start, 2), data, flush=True
            )
    if sum(p["n"] for p in parts) != len(items):
        raise ValueError("Incomplete cache")
    write(
        folder / "complete.json",
        dict(
            config=sha,
            parts=parts,
            seconds=sum(p["seconds"] for p in parts),
            fallbacks=sum(p["fallback"] for p in parts),
            repairs={k: v for p in parts for k, v in p["repairs"].items()},
            agreement=sum(p["agreement"] for p in parts),
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        ),
    )
    print("sealed", digest(folder / "complete.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", type=c.name)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    build(ap.parse_args().exp)
