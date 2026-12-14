"""Fixed candidate-count ablation on remaining Val only. No new generation.

The first four entries are the original deterministic draw. The cost, tie
breaking and actual pixels are identical to the sixteen-way D+ selection.
"""

import argparse
from pathlib import Path

from . import contract as c

if __name__ == "__main__":
    c.protect()

import numpy as np
from PIL import Image

from .. import direct384 as direct
from ..protocol import check, digest, load_png, read, write
from . import partners, plus


def pick(row):
    """Replay the whole ranking first. A four-way win cannot differ if D+ picked 0:4."""
    candidates = row["proposals"]
    choice = partners.choose(candidates, row["full_index"])
    if choice != row["choice"]:
        raise ValueError("Original selection changed")
    slot = min(range(4), key=lambda i: (candidates[i]["cost"]["total"], i))
    if choice["slot"] < 4 and slot != choice["slot"]:
        raise ValueError("Tie break changed")
    selected = candidates[slot]
    return dict(
        index=row["index"],
        full_index=row["full_index"],
        slot=slot,
        proxy=selected["proxy"],
        png=selected["png"],
        sha256=selected["sha256"],
    )


def protocol(source):
    base = c.local(c.BASE / c.name(source))
    plan = read(base / "plan.json")
    if (
        plan["split"] != "val"
        or plan["n"] != 2220
        or plan["arms"] != plus.REMAINING
        or plan["prior"] is None
        or plan["recipe"]["count"] != 16
        or plan["recipe"]["code"]["partners.py"] != digest(partners.__file__)
    ):
        raise ValueError("Expected the locked 2,220-row complement")
    return dict(
        source=source,
        plan=digest(base / "plan.json"),
        code=digest(__file__),
        slots=[0, 1, 2, 3],
        rule="minimum recorded D+ total cost, smaller slot on ties",
    )


def rows(source):
    base = c.local(c.BASE / source)
    lock = read(base / "frozen.json")
    for name in ("plan.json", "selection.json", "smoke.json"):
        check(base / name, lock[name])
    original = read(base / "selection.json")["items"]
    plan = read(base / "plan.json")
    if (
        len(original) != plan["n"]
        or [[t["input"], t["full_index"]] for t in original] != plan["order"]
        or any(t["index"] != i or t["plan"] != lock["plan.json"] for i, t in enumerate(original))
    ):
        raise ValueError("Source order or count changed")
    return original


def bind(dest, source, records):
    """Independent scorer checks that every selected PNG belongs to the sealed row."""
    folder = c.local(c.BASE / c.name(dest))
    original = c.local(c.BASE / c.name(source))
    seal = read(folder / "frozen.json")
    check(original / "frozen.json", seal["source"])
    for name in ("plan.json", "selection.json"):
        check(folder / name, seal[name])
    if read(folder / "plan.json") != protocol(source):
        raise ValueError("Different four-way rule")
    items = read(folder / "selection.json")["items"]
    if len(records) != 2220 or items != [pick(t) for t in records]:
        raise ValueError("Four-way selection drift")
    for row, item in zip(records, items, strict=True):
        mask = row["mask"]
        check(mask["png"], mask["sha256"])
        with Image.open(mask["png"]) as image:
            outside = np.asarray(image) == 0
        rgb = load_png(item["png"], item["sha256"])
        np.testing.assert_array_equal(direct.canvas(row)[0][outside], rgb[outside])
    return [dict(png=x["png"], sha256=x["sha256"]) for x in items]


def run(stage, dest, source):
    folder = c.local(c.BASE / dest)
    base = c.local(c.BASE / source)
    if (base / "evaluation").exists():
        raise ValueError("Lock this control before official scoring")
    plan = protocol(source)
    if stage == "plan":
        folder.mkdir(exist_ok=False)
        write(folder / "plan.json", plan)
        print("Precommitted four candidates", digest(folder / "plan.json"), flush=True)
        return
    if read(folder / "plan.json") != plan:
        raise ValueError("Ranking changed since planning")
    records = rows(source)
    chosen = [pick(t) for t in records]
    for t in chosen:
        path = c.local(c.IMAGES / source / f"{t['index']:04}" / f"{t['slot']:02}.png")
        if Path(t["png"]) != path:
            raise ValueError("Cross-row candidate")
        check(path, t["sha256"])
    write(folder / "selection.json", dict(items=chosen))
    write(
        folder / "frozen.json",
        {
            "source": digest(base / "frozen.json"),
            "plan.json": digest(folder / "plan.json"),
            "selection.json": digest(folder / "selection.json"),
        },
    )
    bind(dest, source, records)
    print("Sealed four-way control", len(chosen), digest(folder / "frozen.json"), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("plan", "seal"))
    ap.add_argument("run", type=c.name)
    ap.add_argument("--source", type=c.name, required=True)
    args = ap.parse_args()
    run(args.stage, args.run, args.source)
