"""Offline, portable controlled galleries. Export RGB, ordinal IDs and aggregates only."""

import argparse
import base64
import io
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .. import direct384 as direct
from ..anon import contract as c
from ..anon import four
from ..protocol import check, digest, load_png, read, write
from . import cascade, cases, movement, report, sources

TEMPLATE = Path(__file__).with_name("album.html")
SHORT = dict(
    Same="同代理", Legacy="旧排序", Balanced="综合", Expression="表情",
    Fast="快速", Scout="学习预筛", Private="隐私", Refined="修正", ScoutEye="预筛修正",
    ScoutOld="预筛旧序", Cascade="按需追加", Union="两组合选",
)
README = """ANONTOKYO D++ 受控图册

请先解压到受控目录，用新版浏览器打开 index.html。页面无需联网。
历史 # 是 384 张开发集中的零基序号。V 是完整有效 Val 中的零基序号。
P 是代理库序号。主图按 256 像素原始画布无损封装，局部放大使用相同原图坐标。
历史七例、随机组和动作专题供目视检查。困难类及救回、丢失分组来自事后统计。
每个候选集合都按实际槽位标出赢家。第 17 张若出现，为同代理修正的第二次成品。
快速路径仅展示完成适配的候选。眼部缺口专题增加风险候选的投影与合成对照。
如有按需追加和两组合选，标记直接指向实际胜出的学习预筛或固定候选槽。
按需追加只在高风险时再调用固定路径，两组合选每次均调用。二者都排除眼部修正槽。
缺口为原眼区内支持度 100% 而细节权重为零的比例，单眼至少 16 像素，两眼取大。
覆盖比例不是眼睛消失的判据。视线、对齐和遮挡均可能改变覆盖。
summary.csv 与 paired.csv 使用统一权重的 2604 张 Val。数字为比例，误差项保留原单位。
confusion.csv 以原图主分类为行、匿名图主分类为列。movement.csv 以误差减少为改善。
单文件预览使用压缩画面。逐像素核验请用无损包。

原图可识别，请勿公开传播。导出包不含模型、身份标签、路径或逐图正式预测。
"""


def page(metadata):
    payload = json.dumps(metadata, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    payload = payload.replace("<", "\\u003c")
    viewer = TEMPLATE.read_text()
    if viewer.count("@@MANIFEST@@") != 1:
        raise ValueError("Gallery template changed")
    return viewer.replace("@@MANIFEST@@", payload)


def sheet(tiles, width):
    if width < 1 or len(tiles) < 1:
        raise ValueError("Invalid gallery")
    image = Image.new("RGB", (width * 256, 256 * ((len(tiles) + width - 1) // width)), "#172021")
    for j, x in enumerate(tiles):
        if x.dtype != np.uint8 or x.shape[:2] != (256, 256):
            raise ValueError("Wrong pixel format")
        image.paste(Image.fromarray(x).convert("RGB"), (256 * (j % width), 256 * (j // width)))
    return image


def save(path, rgb):
    with path.open("xb") as f:
        rgb.save(f, "WEBP", lossless=True, method=1)
    with Image.open(path) as decoded:
        if decoded.size != rgb.size or decoded.convert("RGB").tobytes() != rgb.tobytes():
            raise ValueError("Lossless WebP round-trip failed")


def image(file):
    return load_png(file["png"], file["sha256"])


def gray(file):
    check(file["png"], file["sha256"])
    with Image.open(file["png"]) as src:
        return np.asarray(src.convert("L"))


def eye_fill(proposal):
    eyes = proposal["eyes"]
    if len(eyes) != 2 or any(not 0 <= t["filled"] <= t["visible"] for t in eyes):
        raise ValueError("Invalid eye coverage")
    values = [v["filled"] / v["visible"] for v in eyes if v["visible"] >= 16]
    return max(values, default=None)


def coverage_groups(rows, groups, compact, audit):
    """Surface worst unselected failures too. Do not change any archived decisions."""
    seen = {"候选眼部缺口": [], "入选眼部缺口": []}
    for i, row in enumerate(rows):
        for name, threshold, picked in (("候选眼部缺口", 0.50, False),
                                        ("入选眼部缺口", 0.25, True)):
            eligible = [
                (t["fill"], p, j)
                for p, pool in enumerate(row["pools"]) for j, t in enumerate(pool["records"])
                if t["fill"] is not None and t["fill"] >= threshold
                and (not picked or j in pool["choices"].values())
            ]
            if eligible:
                fraction, pool, slot = max(eligible)
                seen[name].append((i, fraction, pool, slot))
    for name, records in seen.items():
        if not records:
            continue
        records.sort(key=lambda t: -t[1])
        ids = []
        for i, _, pool, slot in records:
            if len(ids) >= 12 and i not in cases.HISTORICAL:
                continue
            ids.append(i)
            target = rows[i].setdefault("proof", [])
            if (pool, slot) not in target:
                target.append((pool, slot))
            if i not in audit:
                audit.append(i)
        groups[name] = compact[name] = ids
    groups["候选与赢家"] = compact["候选与赢家"] = audit
    keep = set(audit)
    for i, row in enumerate(rows):
        if i not in keep:
            row["pools"] = []
    return {k: len(v) for k, v in seen.items()}


def cases_for(name, original):
    data, _ = report.verified(name)
    lock = read(c.BASE / name / "frozen.json")
    np.testing.assert_array_equal(data["paths"], [r["input"] for r in original])
    rows = [dict(arms={}, winners={}, pools=[]) for _ in original]
    for exp in lock["runs"]:
        items = four.rows(exp)
        for r, row, old in zip(rows, items, original, strict=True):
            if (row["full_index"], row["input"]) != (old["full_index"], old["input"]):
                raise ValueError("Gallery population mismatch")
            for k, slot in row["choices"].items():
                candidate = row["proposals"][slot]
                if candidate["sha256"] != row[k]["sha256"]:
                    raise ValueError("Wrong final candidate")
                r["arms"][k] = candidate
                r["winners"][k] = candidate["proxy"]
            members = []
            for t in row["proposals"]:
                short = {k: t[k] for k in ("proxy", "png", "sha256", "layer", "mix")}
                members.append(dict(**short, fill=eye_fill(t)))
            r["pools"].append(dict(
                name="固定候选" if row["mode"] in ("standard", "refined") else
                {"fast": "快速路径", "scout": "学习预筛",
                 "scout_eye": "学习预筛与修正"}[row["mode"]],
                choices=row["choices"], records=members,
            ))
    for j, key in enumerate(lock["arms"], 1):
        np.testing.assert_array_equal(
            data["png_sha256"][:, j], [row["arms"][key]["sha256"] for row in rows]
        )
    return rows, data


def add_pool(row, update):
    """The eye extension may add a new render of the Scout winner but no extra identity."""
    p, = [j for j, r in enumerate(row["pools"]) if "Scout" in r["choices"]]
    old = row["pools"][p]
    new, = update["pools"]
    n = len(old["records"])
    slot = old["choices"]["Scout"]
    if (new["choices"].get("Scout") != slot or n not in (2, 4)
            or new["records"][:n] != old["records"] or len(new["records"]) not in (n, n + 1)
            or new["choices"]["ScoutEye"] not in {slot, n}
            or update["arms"]["Scout"] != row["arms"]["Scout"]
            or update["winners"]["ScoutEye"] != row["winners"]["Scout"]):
        raise ValueError("Updated gallery does not preserve the original choices")
    row["pools"][p] = new
    row["winners"]["ScoutEye"] = update["winners"]["ScoutEye"]
    row["arms"]["ScoutEye"] = update["arms"]["ScoutEye"]


def extension(name, primary, original, rows, data):
    """Join two post-score panels only when their rows, control images and seals agree."""
    extra = read(c.BASE / name / "frozen.json")
    main = read(c.BASE / primary / "frozen.json")
    ix = data["columns"].tolist().index("Scout")
    keys = ("pred_cls", "top1_hit", "cosine")
    blocks = {k: [] for k in keys}
    for part, expected, subset in (
        (extra["prior"], main["prior"], slice(384)), (name, primary, slice(384, None))
    ):
        lock = read(c.BASE / part / "frozen.json")
        if lock["primary"] != expected:
            raise ValueError("Unrelated extension")
        check(c.BASE / expected / "evaluation/completion.json", lock["primary_sha256"])
        added, panel = cases_for(part, original[subset])
        np.testing.assert_array_equal(panel["columns"], ["Dplus", "Scout", "ScoutEye"])
        for k in ("paths", "full_index", "original_classes"):
            np.testing.assert_array_equal(data[k][subset], panel[k])
        for k in keys:
            np.testing.assert_array_equal(data[k][subset][:, ix], panel[k][:, 1])
            blocks[k].append(panel[k][:, 2:])
        for row, update in zip(rows[subset], added, strict=True):
            add_pool(row, update)
    data["columns"] = np.append(data["columns"], "ScoutEye")
    for k, values in blocks.items():
        data[k] = np.concatenate([data[k], np.concatenate(values)], axis=1)
    return digest(c.BASE / name / "evaluation/completion.json")


def tag_routes(row, selected):
    """Use real slots, not proxy IDs, which may recur in both searches."""
    short, = [p for p in row["pools"] if "Scout" in p["choices"]]
    long, = [p for p in row["pools"] if "Legacy" in p["choices"]]
    n = selected["size"]
    if (n not in (2, 4) or len(short["records"]) not in (n, n + 1)
            or len(long["records"]) not in (16, 17)):
        raise ValueError("Unexpected gallery budgets")
    for arm in cascade.NEW:
        slot = selected["choices"][arm]
        available = arm == "Union" or (arm == "Cascade" and selected["extra"])
        if not 0 <= slot < n + 16 * available:
            raise ValueError("Unavailable route slot")
        pool, j = (short, slot) if slot < n else (long, slot - n)
        record = pool["records"][j]
        keys = ("proxy", "png", "sha256", "layer", "mix")
        if arm in row["arms"] or any(record[k] != selected[arm][k] for k in keys):
            raise ValueError("Wrong route candidate")
        pool["choices"][arm] = j
        row["arms"][arm] = record
        row["winners"][arm] = record["proxy"]


def route_panel(name, primary, rows, data):
    prior = read(c.BASE / name / "frozen.json")["prior"]
    dev = read(c.BASE / primary / "frozen.json")["prior"]
    blocks = {k: [] for k in ("pred_cls", "top1_hit", "cosine")}
    for part, parent, ix in ((prior, dev, slice(384)), (name, primary, slice(384, None))):
        lock = read(c.BASE / part / "frozen.json")
        if lock["primary"] != parent:
            raise ValueError("Changed parent panel")
        check(c.BASE / parent / "evaluation/completion.json", lock["primary_sha256"])
        panel, _ = report.verified(part)
        np.testing.assert_array_equal(panel["columns"], ["Dplus", *cascade.ARMS])
        for key in ("paths", "full_index", "original_classes"):
            np.testing.assert_array_equal(data[key][ix], panel[key])
        run, = lock["runs"]
        _, choices = cascade.reopen(run)
        for row, item, expected in zip(rows[ix], choices, panel["png_sha256"], strict=True):
            tag_routes(row, item)
            for j, key in enumerate(cascade.ARMS, 1):
                if row["arms"][key]["sha256"] != expected[j]:
                    raise ValueError("Route score and displayed candidate differ")
        for field in blocks:
            blocks[field].append(panel[field][:, 3:])
    data["columns"] = np.append(data["columns"], list(cascade.NEW))
    for key, parts in blocks.items():
        data[key] = np.concatenate([data[key], np.concatenate(parts)], axis=1)
    return digest(c.BASE / name / "evaluation/completion.json")


def render(root, old, row, keys, audit):
    x, points, _ = direct.canvas(old)
    full = old["full_index"]
    dest = f"{full:04}.webp"
    tiles = [x, image(old["Dplus"]), *(image(row["arms"][k]) for k in keys[2:])]
    save(root / "images" / dest, sheet(tiles, len(keys)))
    info = dict(
        v=full, p=dict(Dplus=old["choice"]["proxy"], **row["winners"]), **cases.detail(points)
    )
    alpha = gray(old["mask"])
    extras = []
    for k in audit:
        winner = row["arms"][k]
        extras += [image(winner["layer"]), gray(winner["mix"]), alpha, tiles[keys.index(k)]]
    for p, j in row.get("proof", []):
        pool = row["pools"][p]
        t = pool["records"][j]
        extras += [image(t["layer"]), gray(t["mix"]), alpha, image(t)]
        info.setdefault("proof", []).append(dict(
            name=pool["name"], proxy=t["proxy"], slot=j, fill=t["fill"],
            arms=[k for k, v in pool["choices"].items() if v == j],
        ))
    save(root / "detail" / dest, sheet(extras, 4))
    if row["pools"]:
        info["pools"] = []
        candidates = []
        for pool in row["pools"]:
            ids = [t["proxy"] for t in pool["records"]]
            choices = pool["choices"]
            count = len(ids) - len(ids) % 2
            winner = "Balanced" if count == 16 else "Scout"
            if (len(set(ids[:count])) != count or count not in (2, 4, 16)
                    or (len(ids) > count and ids[-1] != ids[choices[winner]])
                    or any(info["p"][k] != ids[v] for k, v in choices.items())):
                raise ValueError("Candidate order drift")
            candidates.extend(image(t) for t in pool["records"])
            info["pools"].append(dict(
                name=pool["name"], proxies=ids, choices=choices,
                correction=count if len(ids) > count else None,
                fill=[t["fill"] for t in pool["records"]],
            ))
        save(root / "candidates" / dest, sheet(candidates, 8))
    return info


def inline(file):
    buf = io.BytesIO()
    with Image.open(file) as im:
        im.convert("RGB").save(buf, "JPEG", quality=89, subsampling=0)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def contact(root, meta):
    order = list(cases.HISTORICAL)
    keys = ["Original", "Dplus", meta["focus"], meta["fast"]]
    board = Image.new("RGB", (1090, 54 + 262 * len(order)), "#101515")
    pen = ImageDraw.Draw(board)
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 16)
    for j, title in enumerate(["Original", "D+", "D++ / " + keys[2], "D++ / " + keys[3]]):
        pen.text((56 + 258 * j, 14), title, font=font, fill="#9defce")
    for i, row in enumerate(order):
        full = meta["rows"][row]["v"]
        with Image.open(root / "images" / f"{full:04}.webp") as im:
            y = 48 + 262 * i
            pen.text((4, y + 3), f"#{row:03}", font=font, fill="#9defce")
            pen.text((4, y + 28), f"{full:04}", font=font, fill="white")
            for j, key in enumerate(keys):
                x = 256 * meta["names"].index(key)
                board.paste(im.crop((x, 0, x + 256, 256)), (56 + j * 258, y))
    board.save(root / "historical.png")


def files_for(root, meta):
    files = []
    for r in meta["rows"].values():
        for folder in ("images", "detail", "candidates"):
            if folder == "candidates" and not r.get("pools"):
                continue
            files.append(root / folder / f"{r['v']:04}.webp")
    return sorted(files)


def package(root, name, meta, summary):
    files = [*summary, *files_for(root, meta)]
    target = root.parent / name
    body = page(meta)
    with ZipFile(target, "x", compression=ZIP_STORED, allowZip64=True) as out:
        out.writestr("index.html", body.encode("utf-8"))
        for f in files:
            if f.is_symlink() or not f.is_file():
                raise ValueError("Unexpected export source")
            out.write(f, f.relative_to(root))
    with ZipFile(target) as z:
        names = ["index.html", *(str(f.relative_to(root)) for f in files)]
        if (z.testzip() is not None or z.namelist() != names or len(names) != len(set(names))
                or z.read("index.html").decode("utf-8") != body):
            raise ValueError("Export verification failed")
    print(name, len(meta["rows"]), "cases", target.stat().st_size, digest(target))
    return target


def build(args):
    start = time.perf_counter()
    dest = c.local(c.BASE / args.name)
    root = c.local(dest / "album")
    lock = read(c.BASE / args.run / "frozen.json")
    if lock["prior"] is None:
        raise ValueError("Complete the full paired release first")
    parent = lock["prior"]
    check(c.BASE / parent / "evaluation/completion.json", lock["prior_sha256"])
    _, original = sources.rows()
    motion, _, _, _ = movement.matched(args.baseline, [args.dev_local, args.extra_local])
    dev, _ = report.verified(parent)
    extra, _ = report.verified(args.run)
    for k in report.CONSTANTS:
        np.testing.assert_array_equal(dev[k], extra[k])
    data = {k: np.concatenate([dev[k], extra[k]]) for k in (
        "paths", "full_index", "original_classes", "pred_cls", "top1_hit", "cosine"
    )}
    data["columns"] = dev["columns"]
    first, _ = cases_for(parent, original[:384])
    second, _ = cases_for(args.run, original[384:])
    rows = first + second
    paired = None
    if args.eye_pair:
        paired = extension(args.eye_pair, args.run, original, rows, data)
    routed = route_panel(args.route_pair, args.run, rows, data) if args.route_pair else None
    groups, compact, audit = cases.index(original, data, motion, args.focus, args.fast)
    issues = coverage_groups(rows, groups, compact, audit)
    keys = ["Original", *data["columns"].tolist()]
    if any(k not in cases.TITLES for k in keys) or len(set(keys)) != len(keys):
        raise ValueError("Incorrect gallery arm names")
    comparison = [args.focus, args.fast]
    root.mkdir(exist_ok=False, parents=True)
    for folder in ("images", "detail", "candidates"):
        (root / folder).mkdir()
    info = {}
    with ThreadPoolExecutor(max_workers=4) as workers:
        for offset in range(0, len(rows), 32):
            jobs = {}
            for j in range(offset, min(len(rows), offset + 32)):
                jobs[j] = workers.submit(render, root, original[j], rows[j], keys, comparison)
            info.update({i: job.result() for i, job in jobs.items()})
            if not offset % 256:
                print(len(info), len(rows), round(time.perf_counter() - start, 1))
    config = dict(
        titles=cases.TITLES, short=SHORT, names=keys, audit=comparison,
        focus=args.focus, fast=args.fast,
    )
    all_meta = dict(**config, note="完整 Val · 无损", rows=info, groups=groups)
    selected = sorted({i for ids in compact.values() for i in ids})
    few = dict(
        **config, note="精选 · 无损", rows={i: info[i] for i in selected}, groups=compact,
    )
    (root / "index.html").write_text(page(all_meta))
    (root / "README.txt").write_text(README)
    contact(root, all_meta)
    scores = c.BASE / args.run / "evaluation/census"
    local = c.BASE / args.movement / "evaluation"
    complete = read(local / "complete.json")
    for k in (args.baseline, args.dev_local, args.extra_local):
        check(c.BASE / k / "evaluation/complete.json", complete["sources"][k])
    check(local / "movement.csv", complete["sha256"]["movement.csv"])
    files = [root / "README.txt", root / "historical.png"]
    for f in [*(scores / (k + ".csv") for k in ("summary", "paired", "confusion")),
              local / "movement.csv"]:
        files.append(Path(shutil.copyfile(f, root / f.name)))
    pairs = ((args.eye_pair, paired, "ScoutEye"), (args.route_pair, routed, "Route"))
    for pair, seal, label in pairs:
        if not pair:
            continue
        check(c.BASE / pair / "evaluation/completion.json", seal)
        for key in ("summary", "paired", "confusion"):
            src = c.BASE / pair / "evaluation/census" / f"{key}.csv"
            files.append(Path(shutil.copyfile(src, root / (label + "_" + src.name))))
    quick = dest / "quick.html"
    payload = {str(f.relative_to(root)): inline(f) for f in files_for(root, few)}
    quick.write_text(page(dict(few, note="精选 · JPEG 预览", inline=payload)))
    products = [quick, package(root, "review.zip", few, files)]
    if args.full_zip:
        products.append(package(root, "complete.zip", all_meta, files))
    with (dest / "SHA256SUMS").open("x") as f:
        for path in products:
            f.write(f"{digest(path)}  {path.name}\n")
    write(dest / "complete.json", dict(
        score=digest(c.BASE / args.run / "evaluation/completion.json"),
        movement=digest(local / "complete.json"), code=digest(__file__),
        groups=digest(cases.__file__), viewer=digest(TEMPLATE), hashes=digest(dest / "SHA256SUMS"),
        full=len(info), compact=len(selected), candidates=len(audit), options=vars(args),
        coverage=issues, eye_pair=paired, route_pair=routed,
        seconds=time.perf_counter() - start, index=digest(root / "index.html"),
    ))
    print((dest / "SHA256SUMS").read_text())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for key in ("name", "run", "movement", "dev_local", "extra_local"):
        ap.add_argument(key, type=c.name)
    ap.add_argument("--baseline", type=c.name, default="dpp_act_base")
    ap.add_argument("--focus", default="Balanced")
    ap.add_argument("--fast", default="Fast")
    ap.add_argument("--eye-pair", type=c.name)
    ap.add_argument("--route-pair", type=c.name)
    ap.add_argument("--full-zip", action="store_true")
    cv2.setNumThreads(1)
    build(ap.parse_args())
