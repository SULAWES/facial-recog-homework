"""Offline, self-contained blind review and a separate private scoring key."""

import argparse
import base64
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

FIELDS = ["整体表情", "眉眼", "嘴角", "开口", "遮挡", "明显伪影"]
OPTIONS = ["左更接近", "右更接近", "差不多", "无法判断"]
ARTIFACTS = ["仅左侧", "仅右侧", "两侧都有", "均未见", "无法判断"]


def sample(blind, hard):
    order = blind["order"]
    if sorted(order) != list(range(len(hard))) or len(blind["sides"]) != len(order):
        raise ValueError("Changed blind order")
    n = blind["random"]
    first = order[:n]
    second = [i for i in order[n:] if hard[i]][: blind["diagnostic"]]
    if len(second) != blind["diagnostic"]:
        raise ValueError("Insufficient separate diagnostic cases")
    return [
        (i, "random" if i in first else "diagnostic", blind["sides"][i]) for i in first + second
    ]


def inline(rgb):
    b = io.BytesIO()
    Image.fromarray(rgb).save(b, format="PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode("ascii")


def page(panels):
    packet = json.dumps(panels, separators=(",", ":"))
    token = hashlib.sha256(packet.encode()).hexdigest()[:20]
    data = json.dumps([FIELDS, OPTIONS, ARTIFACTS, token], ensure_ascii=False)
    template = Path(__file__).with_name("swap_review.html").read_text()
    return template.replace("__CONFIG__", data).replace("__PANELS__", packet), token


def summarize(key, responses):
    if responses["survey"] != key["survey"] or len(responses["answers"]) != len(key["rows"]):
        raise ValueError("Answers belong to a different review")
    result = {}
    for row, values in zip(key["rows"], responses["answers"], strict=True):
        out = result.setdefault(row["group"], {k: Counter() for k in FIELDS})
        if len(values) != len(FIELDS):
            raise ValueError("Incomplete answer")
        for k, v in zip(FIELDS, values, strict=True):
            opts = ARTIFACTS if k == FIELDS[-1] else OPTIONS
            if type(v) is not int or not 0 <= v < len(opts):
                raise ValueError("Incomplete or invalid answer")
            out[k][row["sides"][v] if v < 2 else opts[v]] += 1
    return result


def build():
    from . import swap384 as gen
    from .protocol import check, digest, load_png, read, write

    out = gen.REPORT / "evaluation"
    seal = read(out / "completion.json")
    check(gen.REPORT / "frozen.json", seal["frozen"])
    check(out / "predictions.npz", seal["sha256"]["predictions.npz"])
    check(gen.REPORT / "selection.json", read(gen.REPORT / "frozen.json")["selection.json"])
    check(gen.REPORT / "check10.json", read(gen.REPORT / "frozen.json")["check10.json"])
    check(gen.REPORT / "plan.json", read(gen.REPORT / "check10.json")["plan.json"])
    items = read(gen.REPORT / "selection.json")["items"]
    blind = read(gen.REPORT / "plan.json")["blind"]
    with np.load(out / "predictions.npz") as pred:
        np.testing.assert_array_equal(pred["paths"], [r["input"] for r in items])
        hard = ~(pred["pred_cls"][:, :4, 0] == pred["original_classes"][:, 0, None]).any(1)
    if hard.sum() != 104:
        raise ValueError("Unexpected historical subset")
    panels, rows = [], []
    for i, group, flip in sample(blind, hard):
        item = items[i]
        sides = ["A", "S4"] if not flip else ["S4", "A"]
        src = gen.old.checked_source(item)[0]
        imgs = [inline(src)]
        for name in sides:
            choice = item["choices"][name]
            if choice["column"] is None:
                raise ValueError("Missing endpoint. Do not replace review rows.")
            c = item["candidates"][choice["column"]]
            imgs.append(inline(load_png(c["png"], choice["sha256"])))
        panels.append(imgs)
        rows.append(dict(group=group, sides=sides, index=i, full_index=item["full_index"]))
    html, token = page(panels)
    review = gen.REPORT / "blind"
    review.mkdir(exist_ok=False)
    with (review / "review.html").open("x") as f:
        f.write(html)
    write(
        gen.REPORT / "blind_key.json",
        dict(
            survey=token,
            rows=rows,
            html=digest(review / "review.html"),
            template=digest(Path(__file__).with_name("swap_review.html")),
            code=digest(__file__),
        ),
    )
    print("Prepared", len(rows), "blind comparisons. No ratings collected.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses", type=Path)
    args = parser.parse_args()
    if args.responses:
        from .protocol import ROOT, read

        key = read(ROOT / "portrait_val384_swap224/blind_key.json")
        print(json.dumps(summarize(key, read(args.responses)), ensure_ascii=False, indent=2))
    else:
        build()
