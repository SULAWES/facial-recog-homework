"""Append only missing distinct Train pairs to the audited D cache."""

import argparse
import shutil
from pathlib import Path

from ..anon import contract as c

if __name__ == "__main__":
    c.protect(training=True)

import numpy as np

from ..anon import cache, content
from ..protocol import check, digest, read, write

OLD_POOL = "bd37d667281cb9ca2ca2fcab4660f203cfdb6cdb446f97ab776bed61568ea7ed"
OLD_CACHE = "4cc43537c2fa1ae95d23d61471348b54927a782b71bac90e934acc6bda3b52fa"


def joined(old, full, internal):
    """Keep old assignments, then use the unused suffix of the seeded proxy stream."""
    if old[:internal] != full[:internal]:
        raise ValueError("Internal validation changed")
    seen = {r["path"] for r in old}
    by_path = {r["path"]: r for r in full}
    if len(seen) != len(old) or len(by_path) != len(full):
        raise ValueError("Repeated image")
    order = [r["path"] for r in old] + [r["path"] for r in full if r["path"] not in seen]
    if not seen <= by_path.keys():
        raise ValueError("Old selection missing")
    result = [dict(by_path[path], proxy=r["proxy"]) for path, r in zip(order, full, strict=True)]
    if result[: len(old)] != old:
        raise ValueError("Original image, geometry, label or proxy changed")
    return result


def prepare(source, dest):
    prior, old = cache.inputs("train_clean")
    src, full = cache.inputs(source)
    check(prior / "pool.json", OLD_POOL)
    frozen = prior / cache.FOLDER
    check(frozen / "complete.json", OLD_CACHE)
    seal = read(frozen / "complete.json")
    check(frozen / "config.json", seal["config"])
    if read(frozen / "config.json") != cache.signature(prior):
        raise ValueError("Cached renderer changed")
    if (full["internal"], full["train"], full["pilot"]) != (768, 25332, False):
        raise ValueError("Expected full Train after deduplication")
    for k in ("code", "seed", "manifest", "distinct", "reference_excluded", "phash_distance"):
        if old[k] != full[k]:
            raise ValueError(f"Pool contract changed: {k}")
    items = joined(old["items"], full["items"], full["internal"])
    content.verify(dict(full, items=items))
    root = c.local(c.DATA / dest)
    root.mkdir(exist_ok=False)
    with np.load(src / "source.npz") as data:
        by_path = {name: j for j, name in enumerate(data["paths"])}
        chosen = np.asarray([by_path[r["path"]] for r in items])
        if not np.array_equal(np.sort(chosen), data["keep"]):
            raise ValueError("Lost or added an image")
        with (root / "source.npz").open("xb") as f:
            np.savez_compressed(f, **dict(data, chosen=chosen))
    provenance = dict(
        full=digest(src / "pool.json"),
        previous=OLD_POOL,
        cache=OLD_CACHE,
        extension=digest(Path(__file__)),
    )
    plan = dict(full, items=items, source_sha=digest(root / "source.npz"), reuse=provenance)
    write(root / "pool.json", plan)
    folder = root / cache.FOLDER
    folder.mkdir()
    write(folder / "config.json", cache.signature(root))
    sha = digest(folder / "config.json")
    # Independent copies, no shared inodes. Only the manifest binding and elapsed
    # time change. The images, teacher features and pairings are byte-identical.
    for j, record in enumerate(seal["parts"]):
        i = j * cache.CHUNK
        if record != cache.read_part(frozen, i, seal["config"]) or record["n"] != cache.CHUNK:
            raise ValueError("Incomplete D shard")
        file = f"{i:05}.pt"
        shutil.copyfile(frozen / file, folder / file)
        check(folder / file, record["sha256"])
        write(folder / f"{i:05}.json", dict(record, config=sha, seconds=0.0, reused=OLD_CACHE))
    if len(seal["parts"]) * cache.CHUNK != len(old["items"]):
        raise ValueError("D cache length mismatch")
    print("Reused", len(old["items"]), "added", len(items) - len(old["items"]), full["counts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=c.name)
    parser.add_argument("dest", type=c.name)
    args = parser.parse_args()
    prepare(args.source, args.dest)
