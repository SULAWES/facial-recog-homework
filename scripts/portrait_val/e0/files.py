"""Stage boundaries. A run has exactly one preparation, one forward per id and one seal."""

from pathlib import Path

import numpy as np
from PIL import Image

from ..anon import contract as c
from ..protocol import check, digest, read
from . import archive as a

VERSION = "e0-dp-clean52-v1"


def folders(name):
    return tuple(c.local(base / c.name(name)) for base in (a.REPORT, a.IMAGES))


def fingerprints(folder):
    return {f.name: digest(f) for f in sorted(folder.iterdir()) if f.is_file()}


def png(path, rgb):
    with path.open("xb") as out:
        Image.fromarray(rgb).save(out, format="PNG")


def source_path(name, index):
    return folders(name)[1] / f"{index:03}"


def preparation(name):
    root, out = folders(name)
    data = read(root / "plan.json")
    if (
        data["version"] != VERSION
        or data["sample"] != a.SAMPLE
        or data["dp"] != a.FROZEN
        or data["split"] != "val"
        or data["run"] != name
    ):
        raise ValueError("Unexpected preparation")
    for p, h in data["code"].items():
        check(Path(p), h)
    if "initial" in data:
        from .recovery import verify_chain

        verify_chain(data)
    for ref in data["items"]:
        i = ref["index"]
        for filename, sha in ref["inputs"].items():
            check(out / f"{i:03}" / filename, sha)
    for rec in data["partners"].values():
        for filename, sha in rec["files"].items():
            check(Path(rec["directory"]) / filename, sha)
    return data


def verified(name):
    from .recovery import valid

    root, out = folders(name)
    seal = read(root / "frozen.json")
    if set(seal) != {"plan.json", "selection.json"}:
        raise ValueError("Unexpected E0 seal")
    for p, h in seal.items():
        check(root / p, h)
    plan = preparation(name)
    locked = a.locked()
    result = read(root / "selection.json")
    if result["plan"] != seal["plan.json"] or result["n"] != 52:
        raise ValueError("Changed E0 plan")
    items = result["items"]
    for (ref, _), p, t in zip(locked, plan["items"], items, strict=True):
        index = ref["index"]
        if (
            p["row"] != ref
            or t["index"] != index
            or t["partner"] != ref["partner"]
            or t["group"] != ref["group"]
            or t["plan"] != result["plan"]
            or p["index"] != index
        ):
            raise ValueError("Released sample changed")
        d = out / f"{index:03}"
        if t["files"] != fingerprints(d):
            raise ValueError("Changed sealed row")
        ok = t["ok"]
        if ok != ("final.png" in t["files"]) or (not ok and not t.get("reason")):
            raise ValueError("Unsupported failure record")
        if ok:
            if t["calls"] != 1 or not valid(p, t["audit"]):
                raise ValueError("Unverified model inputs")
            for key in (
                "raw",
                "network",
                "native_mask",
                "alpha",
                "projected",
                "direct_detail",
                "final",
            ):
                if key + ".png" not in t["files"]:
                    raise ValueError("Incomplete successful row")
            with (
                Image.open(d / "source.png") as src,
                Image.open(d / "alpha.png") as mask,
                Image.open(d / "final.png") as output,
            ):
                x, y, m = np.array(src), np.array(output), np.array(mask)
            with Image.open(ref["support"]["png"]) as img:
                np.testing.assert_array_equal(m, np.array(img))
            if (
                x.shape != (256, 256, 3)
                or x.shape != y.shape
                or a.fingerprint(x.tobytes()) != ref["rgb"]["source"]
                or not np.array_equal(x[m == 0], y[m == 0])
                or np.array_equal(x, y)
            ):
                raise ValueError("Invalid release")
    if sum(t["ok"] for t in items) != result["success"]:
        raise ValueError("Changed success denominator")
    return plan, items, locked
