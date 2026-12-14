"""Publish the disjoint Val replication separately from the 384-row development set."""

import argparse
import base64
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from .. import direct384 as direct
from ..protocol import BANK, check, digest, load_png, read, write
from . import contract as c
from . import four, gallery, replicate

SIZE = 185
SUMMARY = Path(__file__).with_name("validation.html")
VIEWER = Path(__file__).with_name("validation_album.html")


def encoded(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )


def compact(dev, extra, census, diagnostic):
    """No paths, labels, embeddings or individual predictions in the summary."""
    if (
        [r["n"] for r in (dev, extra, census)] != [384, 2220, 2604]
        or extra["columns"] != replicate.NAMES
        or census["columns"] != ["Dplus"]
        or extra["threshold"] != dev["threshold"]
        or extra["threshold"] != census["threshold"]
    ):
        raise ValueError("Wrong comparison sets")
    values = {}
    for metric, scores in extra["metrics"].items():
        points = dict(
            **scores,
            dev=dev["metrics"][metric]["Dplus"],
            full=census["metrics"][metric]["Dplus"],
        )
        values[metric] = {k: [v["mean"], *v["ci95"]] for k, v in points.items()}
    return dict(
        metrics=values,
        ids=extra["identities"],
        overlap=extra["overlapping_identities"],
        pairs={k: v["all"] for k, v in extra["transitions"].items()},
        joint=extra["diagnostics"]["private_and_retained"]["Dplus"],
        transfer=diagnostic["transfer"]["groups"]["First-First0"]["main"],
    )


def sections(data):
    y = data["original_classes"][:, 0]
    n = len(y)
    if n != 2220:
        raise ValueError("Expected the Val complement")
    subsets = {
        "随机 32 张": np.random.default_rng(42).choice(n, 32, replace=False).tolist(),
        "预检 6 张": list(range(6)),
    }
    for title, a, b in (("残差", 0, 1), ("16 对 4", 2, 3)):
        gain, loss = gallery.cases(y, data["pred_cls"][:, a, 0], data["pred_cls"][:, b, 0])
        for label, ids in (("救回", gain), ("丢失", loss)):
            if ids:
                subsets[f"{title} · {label} {len(ids)} 张"] = ids
    return subsets


def part_name(j):
    return "index.html" if j == 0 else f"part_{j:02}.html"


def page(path, groups, info, images, bank, number=None):
    ids = list(dict.fromkeys(i for g in groups.values() for i in g))
    if set(ids) != set(images) or not all(groups.values()):
        raise ValueError("Image groups changed")
    used = sorted({p for i in ids for p in info[i]["p"]})
    meta = dict(
        groups=groups,
        rows={i: info[i] for i in ids},
        part=number,
        size=SIZE,
        total=len(info),
    )
    head, tail = VIEWER.read_text().split("<!--TILES-->")
    with path.open("x", encoding="utf-8") as stream:
        stream.write(head)
        for prefix, keys, mapping in (("s", ids, images), ("p", used, bank)):
            for i in keys:
                stream.write(f'<script type="application/octet-stream" id="{prefix}{i}">')
                stream.write(base64.b64encode(mapping[i]).decode("ascii"))
                stream.write("</script>\n")
        stream.write(tail.replace("/*INDEX*/", encoded(meta)))


def thumbnails():
    root = direct.ARCHIVE / BANK
    bank = read(root / "manifest.json")["items"]
    blobs = {}
    for j, entry in enumerate(bank):
        file = root / f"proxy_{j:03}.png"
        check(file, entry["image_sha256"])
        with Image.open(file) as im:
            thumb = im.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
        blobs[j] = gallery.lossless([thumb])
    return blobs


def verified(root):
    dest = root / "evaluation"
    seal = read(dest / "completion.json")
    check(root / "frozen.json", seal["frozen"])
    for name, sha in seal["sha256"].items():
        check(dest / name, sha)
    return read(dest / "results.json"), seal


def build(run, prior, control, output):
    base = c.local(c.BASE / run)
    old = c.local(c.BASE / prior)
    dev, _ = verified(old)
    extra, seal = verified(base)
    ev = base / "evaluation"
    check(old / "evaluation/completion.json", seal["prior"])
    check(c.local(c.BASE / control / "frozen.json"), seal["four"])
    secondary = base / "secondary/replication.json"
    audit = read(secondary)
    check(ev / "completion.json", audit["official"])
    check(base / "teacher/complete.json", audit["auxiliary"])
    brief = compact(dev, extra, read(ev / "census.json"), audit)
    with np.load(ev / "predictions.npz") as z:
        data = {k: z[k] for k in ("columns", "paths", "png_sha256", "original_classes", "pred_cls")}
    rows = four.rows(run)
    subset = sections(data)
    sample = set(i for g in subset.values() for i in g)
    names = replicate.NAMES
    np.testing.assert_array_equal(data["paths"], [t["input"] for t in rows])
    np.testing.assert_array_equal(data["columns"], names)
    refs = four.bind(control, run, rows)
    classes = [gallery.ZH[k] for k in extra["classes"]]
    info = {}
    for i, (row, ref) in enumerate(zip(rows, refs, strict=True)):
        selected = four.pick(row)
        row["Four"] = ref
        np.testing.assert_array_equal(data["png_sha256"][i], [row[key]["sha256"] for key in names])
        info[i] = dict(
            ix=row["full_index"],
            p=[row["proposals"][0]["proxy"], selected["proxy"], row["choice"]["proxy"]],
            labels=[classes[data["original_classes"][i, 0]]]
            + [classes[y] for y in data["pred_cls"][i, :, 0]],
        )

    def strip(row):
        files = [row[k] for k in names]
        x = direct.canvas(row)[0]
        frames = [x, *[load_png(ref["png"], ref["sha256"]) for ref in files]]
        return gallery.lossless([Image.fromarray(arr) for arr in frames])

    dest = c.local(base / output)
    dest.mkdir(exist_ok=False)
    bank = thumbnails()
    keep = {}
    # Pages bound browser memory. All images remain embedded and independently viewable.
    with ThreadPoolExecutor(max_workers=4) as pool:
        for j, start in enumerate(range(0, len(rows), SIZE)):
            part = rows[start : start + SIZE]
            ids = list(range(start, start + len(part)))
            images = dict(zip(ids, pool.map(strip, part), strict=True))
            keep.update({i: blob for i, blob in images.items() if i in sample})
            page(dest / part_name(j), {"本卷": ids}, info, images, bank, j)
            print("Verified lossless rows", start + len(part), flush=True)
    page(dest / "sample.html", subset, info, keep, bank)
    with (dest / "summary.html").open("x", encoding="utf-8") as stream:
        stream.write(SUMMARY.read_text().replace("/*DATA*/", encoded(brief)))
    manifest = dict(
        official=digest(ev / "completion.json"),
        replication=digest(secondary),
        code=digest(__file__),
        gallery=digest(gallery.__file__),
        summary_template=digest(SUMMARY),
        viewer_template=digest(VIEWER),
        size=SIZE,
        n=len(rows),
        sample=subset,
        unique=len(keep),
        sha256={p.name: digest(p) for p in sorted(dest.glob("*.html"))},
    )
    write(dest / "completion.json", manifest)
    print("Sealed Val gallery and overview", len(keep), digest(dest / "completion.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=c.name)
    ap.add_argument("--prior", type=c.name, required=True)
    ap.add_argument("--four", type=c.name, required=True)
    ap.add_argument("--out", type=c.name, default="gallery")
    args = ap.parse_args()
    build(args.run, args.prior, args.four, args.out)
