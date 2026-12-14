"""Self-contained, lossless offline comparison of previously sealed PNGs."""

import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .. import direct384 as direct
from ..protocol import BANK, check, digest, load_png, read, write
from . import contract as c
from . import evidence

TEMPLATE = Path(__file__).with_name("gallery.html")
SUMMARY = Path(__file__).with_name("summary.html")
NAMES = dict(
    source="原图",
    proxy="静态代理",
    A="A · 整幅",
    B="B · 直接回贴",
    C0="C0 · 空外观",
    C1="C1 · 动态外观",
    B1="B1 · 扩展",
    B2="B2 · 光照融合",
    D0="D0 · 冻结迁移",
    D="D · 残差适配",
    Dfit="D+ · 同代理",
    Dplus="D+ · 独立选图",
    partner="D+ 代理",
)
ZH = {
    "angry": "愤怒",
    "disgust": "厌恶",
    "fear": "恐惧",
    "happy": "高兴",
    "neutral": "中性",
    "sad": "悲伤",
    "surprise": "惊讶",
}


def cases(y, before, after, limit=6):
    """Choose examples after evaluation, in input order within each source class."""

    def take(mask):
        queue = [np.flatnonzero(mask & (y == k)).tolist() for k in range(7)]
        out = []
        while any(queue):
            out.extend(q.pop(0) for q in queue if q)
        return out[:limit]

    a, b = (before == y), (after == y)
    return take(~a & b), take(a & ~b)


def groups(data, report):
    names = report["columns"]
    result = {"随机 32 张 · 历史同序": direct.RANDOM, "指定 12 张": c.CASES}
    for left, right in (("D0", "D"), ("D", "Dplus")):
        if right not in names:
            continue
        y = data["original_classes"][:, 0]
        before, after = [data["pred_cls"][:, names.index(k), 0] for k in (left, right)]
        title = f"{right.replace('plus', '+')} 对 {left}"
        for label, values in zip(("救回", "丢失"), cases(y, before, after), strict=True):
            if values:
                result[f"{title} · {label} {len(values)} 张"] = values
    return result


def lossless(frames):
    """Verify every embedded 256px RGB tile after a lossless WebP round trip."""
    if not frames or any(frame.mode != "RGB" or frame.size != (256, 256) for frame in frames):
        raise ValueError("Expected 256x256 RGB images")
    sheet = Image.new("RGB", (256 * len(frames), 256))
    for j, frame in enumerate(frames):
        sheet.paste(frame, (256 * j, 0))
    file = io.BytesIO()
    sheet.save(file, format="WEBP", lossless=True, method=2)
    blob = file.getvalue()
    with Image.open(io.BytesIO(blob)) as x:
        if x.mode != "RGB" or x.size != sheet.size or x.tobytes() != sheet.tobytes():
            raise ValueError("Lost pixels while packing")
    return blob


def album(dest, sections, columns, classes, meta, strips):
    ids = list(dict.fromkeys(i for group in sections.values() for i in group))
    if not ids or set(ids) != set(strips) or any(not v for v in sections.values()):
        raise ValueError("Album manifest mismatch")
    head, tail = TEMPLATE.read_text().split("<!--IMAGES-->")
    config = dict(
        groups=sections,
        cols=columns,
        labels=[NAMES[k] for k in columns],
        classes=[ZH[k] for k in classes],
        rows={i: meta[i] for i in ids},
    )
    index = json.dumps(config, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    with dest.open("x", encoding="utf-8") as out:
        out.write(head)
        for i in ids:
            out.write(f'<script type="application/octet-stream" id="s{i}">')
            out.write(base64.b64encode(strips[i]).decode("ascii"))
            out.write("</script>\n")
        out.write(tail.replace("/*INDEX*/", index))


def summary_page(report, path):
    """Only aggregates and paired intervals are included. No paths or predictions."""
    columns = report["columns"]
    compact = dict(
        arms=columns,
        labels={k: NAMES[k] for k in columns},
        classes=report["classes"],
        metrics={
            k: {col: [obj["mean"], *obj["ci95"]] for col, obj in values.items()}
            for k, values in report["metrics"].items()
        },
        flips={
            k: [t["all"]["rescued"], t["all"]["lost"]] for k, t in report["transitions"].items()
        },
    )
    payload = json.dumps(
        compact, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", r"\u003c")
    with path.open("x", encoding="utf-8") as out:
        out.write(SUMMARY.read_text().replace("/*DATA*/", payload))


def build(runs, dest):
    rows, series, data, reports, locks = evidence.read_seals(runs)
    report = reports[runs[-1]]
    sample = groups(data, report)
    ids = list(dict.fromkeys(i for group in sample.values() for i in group))
    full = {"全部 384 张": list(range(len(rows))), **sample}
    keys = ["source", "proxy", *series]
    if "Dplus" in series and "choice" in series["Dplus"][0]:
        keys.append("partner")
    bank = direct.ARCHIVE / BANK
    manifest = read(bank / "manifest.json")["items"]
    thumbs = {}

    def thumb(k):
        if k not in thumbs:
            path = bank / f"proxy_{k:03}.png"
            check(path, manifest[k]["image_sha256"])
            with Image.open(path) as im:
                thumbs[k] = im.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
        return thumbs[k]

    dest.mkdir(exist_ok=False)
    strips, meta = {}, {}
    for i, row in enumerate(rows):
        proxy = row["A"]["proxy"]
        frames = [Image.fromarray(direct.canvas(row)[0]), thumb(proxy)]
        for key, items in series.items():
            t = items[i][key]
            frames.append(Image.fromarray(load_png(t["png"], t["sha256"])))
        partner = None
        if "partner" in keys:
            partner = series["Dplus"][i]["choice"]["proxy"]
            frames.append(thumb(partner))
        meta[i] = dict(
            proxy=proxy,
            partner=partner,
            fallback=row["A"]["fallback"],
            truth=int(data["original_classes"][i, 0]),
            pred=data["pred_cls"][i, :, 0].tolist(),
        )
        strips[i] = lossless(frames)
        if not (i + 1) % 32:
            print("Checked tiles", i + 1, "of", len(rows), flush=True)
    album(dest / "sample.html", sample, keys, report["classes"], meta, {i: strips[i] for i in ids})
    album(dest / "index.html", full, keys, report["classes"], meta, strips)
    summary_page(report, dest / "summary.html")
    write(
        dest / "completion.json",
        dict(
            frozen=locks,
            columns=keys,
            sample=sample,
            unique=len(ids),
            count=len(rows),
            code=digest(__file__),
            template=digest(TEMPLATE),
            summary_template=digest(SUMMARY),
            audit=digest(evidence.__file__),
            sha256={
                filename: digest(dest / filename)
                for filename in ("sample.html", "index.html", "summary.html")
            },
        ),
    )
    print("Verified lossless sample and full album", len(ids), digest(dest / "completion.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=c.name)
    parser.add_argument("--out", type=c.name, default="gallery")
    args = parser.parse_args()
    build(args.runs, c.local(c.BASE / args.runs[-1] / args.out))
