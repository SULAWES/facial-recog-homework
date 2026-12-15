"""Read only the three needed gallery tiles per row and bind D+'s selected proxy.

The sample is a historical object. Never use the captions' model predictions.
"""

import base64
import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

NAME = "hyperswap_e0"
REPORT = Path("outputs/reports/val") / NAME
IMAGES = Path("outputs/val/anonymized") / NAME
MODELS = Path("checkpoints/anonymizer") / NAME
DP = REPORT.parent / "liveportrait_anon/dp_clean"
ALBUM = "936b2b3a932caab9b6f5eaf59501e876b2d0b6a424c613bc4a2c53857029a8c0"
SAMPLE = "3eebebb9bb7a3e7b9aa1ac359c5ca93e60d54bbd7ca34d4afe21a675cc268585"
FROZEN = "374a769c189e557663185bc95b43ab1256b266176efd72717d0e952f2083a1d9"
EVALUATED = "b65c65d3004147c3cadaefac06eea5da7e870b500f71f7c436973028511eab47"
COLUMNS = "source proxy A B C0 C1 B1 B2 D0 D Dfit Dplus partner".split()
RANDOM = np.random.default_rng(42).choice(384, 32, replace=False).tolist()
FOCUS = [47, 186, 287, 311, 307]


def fingerprint(data):
    return hashlib.sha256(data).hexdigest()


def checked(path, expected):
    data = path.read_bytes()
    if fingerprint(data) != expected:
        raise ValueError(f"Changed archive: {path}")
    return data


def group(index):
    return "random32" if index in RANDOM else "diagnostic20"


def indices(meta):
    groups = list(meta["sample"].values())
    ids = list(dict.fromkeys(i for g in groups for i in g))
    if (
        meta["columns"] != COLUMNS
        or meta["count"] != 384
        or meta["frozen"]["dp_clean"] != EVALUATED
        or meta["sha256"]["sample.html"] != SAMPLE
        or groups[0] != RANDOM
        or len(ids) != 52
        or meta["unique"] != 52
        or not set(FOCUS) <= set(ids) <= set(range(384))
    ):
        raise ValueError("Wrong historical sample, ordering or columns")
    return ids


def tiles(manifest=DP / "gallery/completion.json", page=DP / "gallery/sample.html"):
    """Retain the historical first occurrence, even for repeated diagnostic examples."""
    ids = indices(json.loads(checked(manifest, ALBUM)))
    raw = checked(page, SAMPLE)
    data = re.findall(rb'id="s(\d+)">([^<]+)</script>', raw)
    pairs = re.findall(rb'"(\d+)":\{"proxy":(\d+),"partner":(\d+),', raw)
    if [int(k) for k, _ in data] != ids or [int(k) for k, _, _ in pairs] != ids:
        raise ValueError("Embedded rows differ from the approved sample")
    result = {}
    for (k, encoded), (_, old, partner) in zip(data, pairs, strict=True):
        with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as sheet:
            if sheet.mode != "RGB" or sheet.size != (256 * len(COLUMNS), 256):
                raise ValueError("Unexpected strip size")
            digests = {}
            for key in ("source", "Dplus", "partner"):
                j = COLUMNS.index(key)
                digests[key] = fingerprint(sheet.crop((256 * j, 0, 256 * j + 256, 256)).tobytes())
        result[int(k)] = dict(proxy=int(old), partner=int(partner), rgb=digests)
    return result


def selected(item, tile, i):
    slot = item["choice"]["slot"]
    bank = item["proposals"]
    if len(bank) != 16 or not 0 <= slot < 16 or len({r["proxy"] for r in bank}) != 16:
        raise ValueError("Invalid historical slot list")
    ref = bank[slot]
    if (
        item["index"] != i
        or tile["proxy"] != item["A"]["proxy"]
        or tile["partner"] != item["choice"]["proxy"]
        or tile["partner"] != ref["proxy"]
        or not 0 <= tile["partner"] < 64
        or any(item["Dplus"][k] != ref[k] for k in ("png", "sha256"))
        or Path(ref["png"])
        != IMAGES.parent / "liveportrait_anon/dp_clean" / f"{i:04}" / f"{slot:02}.png"
    ):
        raise ValueError(f"Historical D+ output/partner mismatch at {i}")
    return slot


def verify_tiles(src, proxy, dp, tile):
    if proxy.size != (1024, 1024) or proxy.mode != "RGB":
        raise ValueError("Expected the full-resolution synthetic partner")
    thumb = proxy.resize((256, 256), Image.Resampling.LANCZOS)
    for k, x in (("source", src), ("partner", thumb), ("Dplus", dp)):
        if fingerprint(x.tobytes()) != tile["rgb"][k]:
            raise ValueError(f"Album pixels differ for {k}")


def locked():
    """Check metadata of the development split. Decode image files only for the 52 ids."""
    from .. import direct384 as direct
    from ..anon import contract as c
    from ..protocol import BANK, check, load_png, read

    c.local(DP)
    check(DP / "frozen.json", FROZEN)
    sealed = read(DP / "frozen.json")
    for name, sha in sealed.items():
        check(DP / name, sha)
    plan = read(DP / "plan.json")
    items = read(DP / "selection.json")["items"]
    if plan["split"] != "val" or plan["n"] != 384 or len(items) != 384 or plan["prior"] is not None:
        raise ValueError("Expected the D+ development set")
    full, ix, historical = direct.inputs()
    bank = direct.ARCHIVE / BANK
    manifest = read(bank / "manifest.json")["items"]
    refs = []
    for i, tile in tiles().items():
        t, r = items[i], historical[i]
        slot = selected(t, tile, i)
        folder = c.local(IMAGES.parent / "liveportrait_anon/dp_clean" / f"{i:04}")
        if (
            t != read(folder / "trace.json")
            or t["plan"] != sealed["plan.json"]
            or t["full_index"] != ix[i]
            or plan["order"][i] != [t["input"], ix[i]]
            or any(
                t[k] != r[k]
                for k in ("input", "full_index", "box", "five", "source_geometry_digest", "A")
            )
            or Path(t["mask"]["png"]) != folder / "support.png"
        ):
            raise ValueError(f"Source and D+ trace do not refer to the same row {i}")
        src, points, five = direct.canvas(r)
        donor = tile["partner"]
        name = bank / f"proxy_{donor:03}.png"
        info = manifest[donor]
        check(name, info["image_sha256"])
        dp = load_png(t["Dplus"]["png"], t["Dplus"]["sha256"])
        with Image.open(name) as im:
            verify_tiles(src, im.convert("RGB"), dp, tile)
        path = Path(t["mask"]["png"])
        check(path, t["mask"]["sha256"])
        with Image.open(path) as m:
            mask = np.array(m)
        if mask.shape != (256, 256) or mask.dtype != np.uint8 or not mask.any():
            raise ValueError("Invalid D+ support")
        np.testing.assert_array_equal(src[mask == 0], dp[mask == 0])
        row = dict(
            index=i,
            group=group(i),
            full_index=ix[i],
            input=t["input"],
            source_geometry_digest=t["source_geometry_digest"],
            five=five.tolist(),
            box=t["box"],
            partner=donor,
            proxy=tile["proxy"],
            slot=slot,
            seed=info["seed"],
            partner_png=str(name),
            partner_sha=info["image_sha256"],
            rgb=tile["rgb"],
            support=t["mask"],
            Dplus={k: t["Dplus"][k] for k in ("png", "sha256")},
        )
        refs.append((row, full[ix[i]]))
    if len({r["full_index"] for r, _ in refs}) != 52 or len({r["input"] for r, _ in refs}) != 52:
        raise ValueError("Duplicate source")
    return refs
