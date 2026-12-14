"""Select and lock a class-enriched Train cohort after reserving internal validation."""

import argparse
import time
from pathlib import Path

from . import contract as c

if __name__ == "__main__":
    c.protect(training=True)

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from facial_recog.core.config import load_runtime_config
from facial_recog.datasets.manifest import read_manifest
from facial_recog.datasets.transforms import clip_box
from facial_recog.preprocessing.face_geometry import (
    load_geometry,
    source_image_to_canvas,
    source_to_canvas_box,
)

from ..generate import CACHE
from ..protocol import check, digest, read, write
from ..subset384 import CACHE_SHA
from . import teachers
from .fusion import pixels

HOME = Path("../facial-recog-homework").resolve()
CELEBA = load_runtime_config("configs/data.yaml", "data")["celebahq"]
GEOM = Path("data/processed/celebahq/geometry")
MANIFEST_SHA = "417b0c991c8a320c4d5cc1975c191f9ceb1be0f068a5f532685263d56d88b81e"
SEED = 20261215


def paths():
    check(CELEBA["manifest"], MANIFEST_SHA)
    check(HOME / CACHE / "cache.json", CACHE_SHA)
    reference = {r["path"] for r in read(HOME / CACHE / "cache.json")["pairs"]}
    train = read_manifest(CELEBA["manifest"], "train")
    if len(train) != 27000 or len({r.path for r in train}) != 27000:
        raise ValueError("Train manifest drift")
    return [r.path for r in train if r.path not in reference and geom_path(r.path).is_file()]


def geom_path(path):
    return GEOM / Path(path).with_suffix(".npz")


def source(path):
    gp = geom_path(path)
    file = Path(CELEBA["root"]) / path
    g = load_geometry(gp)
    with Image.open(file) as im:
        x = source_image_to_canvas(im.convert("RGB"), g)
    box = clip_box(source_to_canvas_box(g.face_box, g), (256, 256))
    return np.array(x), np.asarray(box, np.int32), g, digest(file) + digest(gp)


class Sources(Dataset):
    def __init__(self, names):
        self.names = names

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        x, box, _, signature = source(self.names[i])
        return x, box, signature


def balanced(y, n):
    """Without replacement. Exhaust small classes before distributing the remainder."""
    y = np.asarray(y)
    if not 0 < n <= len(y) or not np.isin(y, np.arange(7)).all():
        raise ValueError("Invalid selection")
    rank = np.zeros(len(y), np.int64)
    for k in range(7):
        rank[y == k] = np.arange((y == k).sum())
    return np.sort(np.argsort(rank, kind="stable")[:n])


@torch.inference_mode()
def run(exp, train, val, pilot):
    start = time.perf_counter()
    root = c.local(c.DATA / exp)
    usable = paths()
    if min(train, val) <= 0 or train + val > len(usable):
        raise ValueError("Invalid internal split")
    root.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(SEED)
    pool = rng.permutation(usable).tolist()
    if pilot:
        pool = pool[: train + val]
    print("CelebA-HQ Train only", len(usable), "pool", len(pool), "internal", val)
    vit = teachers.vit_teacher()
    scores, signatures = [], []
    dl = DataLoader(Sources(pool), batch_size=64, num_workers=6, pin_memory=True)
    for i, (rgb, box, sha) in enumerate(dl):
        out = teachers.logits(vit, pixels(rgb.cuda()), box.cuda())
        scores.append(out.cpu())
        signatures.extend(sha)
        if i % 40 == 0:
            print(i, len(dl), round(time.perf_counter() - start, 2), flush=True)
    prob = torch.cat(scores)
    if not torch.isfinite(prob).all():
        raise ValueError("Nonfinite source scores")
    y = prob.argmax(1).numpy()
    chosen = np.r_[np.arange(val), balanced(y[val:], train) + val]
    proxies = rng.integers(0, 64, len(chosen))
    entries = [
        dict(
            path=pool[j],
            signature=signatures[j],
            proxy=int(proxies[i]),
            source_class=int(y[j]),
            group="internal" if i < val else "train",
        )
        for i, j in enumerate(chosen)
    ]
    with (root / "source.npz").open("xb") as f:
        np.savez_compressed(f, paths=pool, logits=prob.numpy(), chosen=chosen)
    result = dict(
        dataset="celebahq",
        split="train",
        manifest=MANIFEST_SHA,
        reference_excluded=CACHE_SHA,
        seed=SEED,
        valid_pool=len(usable),
        pool=len(pool),
        counts={
            key: np.bincount(values, minlength=7).tolist()
            for key, values in (("pool", y), ("internal", y[:val]), ("train", y[chosen[val:]]))
        },
        train=train,
        internal=val,
        pilot=pilot,
        items=entries,
        source_sha=digest(root / "source.npz"),
        code={str(p): digest(p) for p in (__file__, teachers.__file__)},
        seconds=time.perf_counter() - start,
    )
    write(root / "pool.json", result)
    print("locked", result["counts"], result["seconds"], digest(root / "pool.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("exp", type=c.name)
    p.add_argument("--train", type=int, default=8192)
    p.add_argument("--val", type=int, default=768)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    run(args.exp, args.train, args.val, args.pilot)
