"""Lossless six-column contact sheets and self-contained offline galleries."""

import base64
import io
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from . import direct384 as direct
from . import guided384 as guided
from .protocol import BANK, check, digest, load_png, read, write

OUT = guided.REPORT / "gallery"
TEMPLATE = Path(__file__).with_name("guided384.html")
CASES = [30, 268, 278, 355, 311, 263, 287]
LABELS = ["Source", "Static proxy", "A   C+", "B   Direct", "C0   Null", "C1   Guided"]
B_SEAL = "495b0c5ff5db1f1fc9eade7c0bb821197a14e66aae17d98c7799d0fe907734da"


def strip(images):
    if len(images) != 6 or any(im.size != (256, 256) or im.mode != "RGB" for im in images):
        raise ValueError("Expected six RGB canvases")
    row = Image.new("RGB", (1536, 256))
    for j, im in enumerate(images):
        row.paste(im, (j * 256, 0))
    f = io.BytesIO()
    row.save(f, format="PNG", compress_level=3)
    return f.getvalue()


def panel(strips, order, dest, scale=1):
    width = 256 * scale
    height = width + 30 * scale
    sheet = Image.new("RGB", (6 * width, height * len(order)), "#111820")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 14 * scale)
    for y, i in enumerate(order):
        for j, text in enumerate(LABELS):
            label = (f"#{i:03}   " if j == 0 else "") + text
            draw.text(
                (j * width + 8 * scale, y * height + 6 * scale),
                label,
                font=font,
                fill="#89e5c5" if j in (0, 5) else "#f0f4f8",
            )
        with Image.open(io.BytesIO(strips[i])) as row:
            for j in range(6):
                tile = row.crop((256 * j, 0, 256 * (j + 1), 256))
                if scale > 1:
                    tile = tile.resize((width, width), Image.Resampling.LANCZOS)
                sheet.paste(tile, (j * width, y * height + 30 * scale))
    direct.save(dest, sheet)


def album(dest, strips, groups, proxies, originals):
    # Stream each PNG into an inert element. Decode only the visible page, even offline.
    start, end = TEMPLATE.read_text().split("<!--IMAGES-->")
    index = json.dumps(dict(groups=groups, proxies=proxies), ensure_ascii=False)
    with dest.open("x", encoding="utf-8") as f:
        f.write(start)
        for prefix, entries in (("s", strips), ("p", originals)):
            for i, data in entries.items():
                f.write(f'<script type="application/octet-stream" id="{prefix}{i}">')
                f.write(base64.b64encode(data).decode("ascii"))
                f.write("</script>\n")
        f.write(end.replace("/*INDEX*/", index))


def main():
    _, _, rows = direct.inputs()
    items = guided.sealed(rows)
    check(direct.REPORT / "frozen.json", B_SEAL)
    for n, sha in read(direct.REPORT / "frozen.json").items():
        check(direct.REPORT / n, sha)
    sample = read(direct.REPORT / "plan.json")["random32"]
    if len(set(sample)) != 32 or sample != direct.RANDOM:
        raise ValueError("Direct Composite order differs")
    previous = read(direct.REPORT / "selection.json")["items"]
    bank = direct.ARCHIVE / BANK
    manifest = read(bank / "manifest.json")["items"]
    OUT.mkdir(exist_ok=False)
    strips, originals, thumbs = {}, {}, {}
    proxies = []
    for i, (r, t, b) in enumerate(zip(rows, items, previous, strict=True)):
        if b["index"] != i or b["input"] != r["input"] or b["A"] != t["A"]:
            raise ValueError("Direct Composite row mismatch")
        k = t["A"]["proxy"]
        proxies.append(k)
        if k not in originals:
            path = bank / f"proxy_{k:03}.png"
            check(path, manifest[k]["image_sha256"])
            originals[k] = path.read_bytes()
            with Image.open(path) as im:
                thumbs[k] = im.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS)
        cells = [Image.fromarray(direct.canvas(r)[0]), thumbs[k]]
        for rec in (t["A"], b["B"], t["C0"], t["C1"]):
            cells.append(Image.fromarray(load_png(rec["png"], rec["sha256"])))
        strips[i] = strip(cells)
    groups = {"随机 32 张 · B 同序": sample, "指定 7 张": CASES}
    subset = {i: strips[i] for i in dict.fromkeys(sample + CASES)}
    album(OUT / "sample.html", subset, groups, [], {})
    panel(strips, sample, OUT / "random32.png")
    panel(strips, CASES, OUT / "cases_2x.png", scale=2)
    print("Sample and cases ready", flush=True)
    album(OUT / "index.html", strips, {"全部 384 张": list(strips), **groups}, proxies, originals)
    for i in range(0, 384, 16):
        panel(strips, range(i, i + 16), OUT / f"comparison_{i:03}.png")
    write(
        OUT / "completion.json",
        dict(
            frozen=digest(guided.REPORT / "frozen.json"),
            direct=B_SEAL,
            random32=sample,
            cases=CASES,
            script=digest(__file__),
            template=digest(TEMPLATE),
            sha256={f.name: digest(f) for f in sorted(OUT.iterdir())},
        ),
    )
    print("Verified source and output hashes for all 384 rows.", flush=True)


if __name__ == "__main__":
    main()
