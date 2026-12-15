"""Resumable Train-only auxiliary targets on sealed or completed cache shards."""

import argparse
import fcntl
import time
from pathlib import Path

from ..anon import contract as c

if __name__ == "__main__":
    c.protect(training=True)

import cv2
import numpy as np
import torch

from facial_recog.datasets.transforms import clahe_gray

from ..anon import cache, content, fusion, train, votes
from ..protocol import ASSETS, LOCK, check, digest, read, write
from . import mesh, signals

VOTES = "ferplus_v1"
VOTE_SHA = "7011db45363a1eb7d6ed7abe84a35e8cc312e1f5345ae7d3e066087b9652f225"


def vote_model():
    check(c.CKPT / VOTES / "votes.pt", VOTE_SHA)
    return votes.load(VOTES)


def class_order():
    config = ASSETS / "validated/vit/config.json"
    check(config, read(LOCK)["files"]["vit/config.json"])
    order = [read(config)["id2label"][str(j)].lower() for j in range(7)]
    if tuple(order) != signals.CLASSES:
        raise ValueError("ViT class order changed")
    return order


@torch.no_grad()
def posterior(model, frames, boxes):
    gray = []
    for im, (x0, y0, x1, y1) in zip(frames, boxes, strict=True):
        if not (0 <= x0 < x1 <= 256 and 0 <= y0 < y1 <= 256):
            raise ValueError("Invalid vote crop")
        gray.append(clahe_gray(im[y0:y1, x0:x1], size=(112, 112)))
    x = torch.from_numpy(np.stack(gray)[:, None]).float().cuda() / 127.5 - 1
    with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
        a, b = model(torch.cat([x, x.flip(-1)])).softmax(1).chunk(2)
    return (a + b) * 0.5


@torch.no_grad()
def compare(logits, vote, names):
    return signals.disagreement(logits.softmax(1), vote, names, votes.CLASSES)


@torch.no_grad()
def local(net, rgb, theta, alpha=None):
    points, presence = net.measure(rgb, theta)
    values = signals.describe(points)
    info = dict(action=values, presence=presence.sigmoid())
    if alpha is not None:
        info["visible"] = signals.reliability(points, presence, values, rgb, alpha, theta)
    return info


def contract(root):
    return dict(
        cache=digest(root / cache.FOLDER / "config.json"),
        mesh=digest(c.CKPT / mesh.DEFAULT / "complete.json"),
        votes=VOTE_SHA,
        classes=class_order(),
        hashes={
            Path(file).name: digest(file)
            for file in (__file__, mesh.__file__, signals.__file__, votes.__file__)
        },
    )


@torch.inference_mode()
def compute(block, net, model, order, verify):
    src = block["src"].numpy()
    box = block["box"].numpy()
    vote = posterior(model, src, box)
    if verify:
        with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
            single = votes.posterior(model, [src[0]], box[0])
        np.testing.assert_allclose(single[0], vote[0].cpu().numpy(), atol=1e-5, rtol=1e-5)
    values = compare(block["logits"].cuda(), vote, order)
    values["vote"] = vote
    for k, prefix in (("src", ""), ("base", "draft_")):
        result = []
        for j in range(0, len(src), 16):
            sl = slice(j, j + 16)
            alpha = block["alpha"][sl].cuda() if k == "src" else None
            rgb = fusion.pixels(block[k][sl].cuda())
            result.append(local(net, rgb, block["theta"][sl].cuda(), alpha))
        for name in result[0]:
            values[prefix + name] = torch.cat([r[name] for r in result])
    if not all(v.isfinite().all() for v in values.values()):
        raise ValueError("Invalid local or teacher targets")
    return {k: v.cpu() for k, v in values.items()}


def verify_part(dest, i, part, sha):
    record = read(dest / f"{i:05}.json")
    if (record["input"], record["config"], record["start"], record["n"]) != (
        part["sha256"], sha, i, part["n"]
    ):
        raise ValueError("Stale auxiliary shard")
    check(dest / f"{i:05}.pt", record["sha256"])
    return record


def build(exp, name):
    root, plan = cache.inputs(exp)
    if (plan["internal"], plan["train"], plan["pilot"]) != (768, 25332, False):
        raise ValueError("Unexpected pool")
    folder = root / cache.FOLDER
    if read(folder / "config.json") != cache.signature(root):
        raise ValueError("Cache signature drift")
    dest = c.local(root / name)
    dest.mkdir(exist_ok=True)
    lock = (dest / "lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = contract(root)
    if not (dest / "config.json").exists():
        write(dest / "config.json", config)
    if config != read(dest / "config.json") or (dest / "complete.json").exists():
        raise ValueError("Targets sealed or inputs changed")
    sha = digest(dest / "config.json")
    net = mesh.load().cuda()
    model = vote_model()
    parts, all_values = [], []
    start = time.perf_counter()
    items = plan["items"]
    for i in range(0, len(items), cache.CHUNK):
        if not (folder / f"{i:05}.json").is_file():
            print("Partial cache through", i, "resume with same command once ready")
            return
        part = cache.read_part(folder, i, config["cache"])
        record = dest / f"{i:05}.json"
        tick = time.perf_counter()
        path = dest / f"{i:05}.pt"
        if not record.exists():
            block = train.load(folder / path.name)
            content.verify_canvases(block["src"].numpy(), items[i : i + part["n"]])
            values = compute(block, net, model, config["classes"], i == 0)
            cache.atomic_save(path, values)
            write(record, dict(
                start=i, n=part["n"], input=part["sha256"], config=sha, sha256=digest(path),
                seconds=time.perf_counter() - tick,
            ))
        parts.append(verify_part(dest, i, part, sha))
        all_values.append(train.load(path))
        if i % 1024 == 0:
            print(i, len(items), round(time.perf_counter() - start, 2), flush=True)
    base = read(folder / "complete.json")
    if [r["input"] for r in parts] != [r["sha256"] for r in base["parts"]]:
        raise ValueError("Cache changed during target generation")
    stats = {}
    for key in all_values[0]:
        x = torch.cat([v[key] for v in all_values])[plan["internal"]:]
        stats[key] = dict(mean=x.mean(0).tolist(), std=x.std(0, unbiased=False).tolist())
        if x.ndim == 1:
            stats[key]["q"] = torch.quantile(x, torch.tensor([0.1, 0.5, 0.9, 0.99])).tolist()
    write(dest / "complete.json", dict(
        config=sha, base=digest(folder / "complete.json"), parts=parts, train=stats,
        seconds=sum(r["seconds"] for r in parts),
        peak_mib=torch.cuda.max_memory_allocated() / 2**20,
    ))
    print("Sealed targets", digest(dest / "complete.json"), stats["g"], stats["visible"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", type=c.name)
    ap.add_argument("name", type=c.name)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    build(args.exp, args.name)
