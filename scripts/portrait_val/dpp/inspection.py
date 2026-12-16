"""Summarize swapped defect screens. Keep all individual findings in the controlled album tree."""

import argparse
from zipfile import ZipFile

from ..anon import contract as c
from ..protocol import check, digest, read, write
from . import visual_check as qc

NAMES = ("开合", "视线", "眼球", "眼镜", "嘴形", "重影", "边界", "遮挡")


def counts(items, column, width):
    """Only a stable yes is a flag. An uncertain item is never counted as a clear no."""
    keys = qc.CODES[:width]
    table = {k: dict(yes=0, no=0, unsure=0, changed=0) for k in keys}
    any_flag = valid = 0
    for row in items:
        if row["flags"] is None:
            continue
        valid += 1
        any_flag += bool(row["flags"][column])
        a, b = [ballot[column] for ballot in row["votes"]]
        for k, x, y in zip(keys, a[:width], b[:width], strict=True):
            kind = {"1": "yes", "0": "no", "2": "unsure"}[x] if x == y else "changed"
            table[k][kind] += 1
    return dict(n=len(items), valid=valid, any_flag=any_flag, fields=table)


def note(item, column, width):
    if item["flags"] is None:
        return "格式无效"
    a, b = [ballot[column] for ballot in item["votes"]]
    value = [name for i, name in enumerate(NAMES[:width]) if a[i] == b[i] == "1"]
    unclear = [name for i, name in enumerate(NAMES[:width]) if a[i] != b[i] or a[i] == "2"]
    caution = "（待查 " + "、".join(unclear) + "）" if unclear else ""
    return ("、".join(value) or "无双向提示") + caution


def build(meta, records, album="dpp_album"):
    c.name(album)
    plan = qc.plan(meta, False)
    if [tuple(r["job"]) for r in records] != plan:
        raise ValueError("Screening tasks or order changed")
    groups = {}
    lines = [
        "# 双向机器筛查 · 受控目检清单", "",
        "按图册顺序优先列历史七例。两种位置都提示同一问题才记入。位置变化或无法判断列为待查。",
        "机器可能遗漏缺陷。无双向提示不等于图像正常。贴回前后只检查前六项，忽略边界和遮挡。",
        "请先独立完成匿名答卷再查看本表。在图册输入 V 后的数字即可跳转。", "",
        f"[完整图册](../{album}/album/index.html) · "
        f"[七例总览](../{album}/album/historical.png)", "",
        "| 序号 | 左列内容 | 左列提示 | 右列内容 | 右列提示 |",
        "| --- | --- | --- | --- | --- |",
    ]
    historical = meta["groups"]["历史七例"]
    random = meta["groups"]["全量随机 32"]
    for (j, a, b), item in zip(plan, records, strict=True):
        row = meta["rows"][str(j)]
        layer = a in ("layer", "gap")
        if qc.stable(*item["votes"], layer=layer) != item["flags"]:
            raise ValueError("Changed flag record")
        if a == "Original":
            keys = ["null"]
            left = right = "原图"
        elif a == "Dplus":
            keys = ["all_" + b]
            if j in historical:
                keys.append("history_" + b)
            if j in random:
                keys.append("random_" + b)
            left, right = "D+", b
        elif a == "layer":
            keys = ["layers_" + b]
            left, right = b + " 投影", b + " 成品"
        else:
            keys = ["gaps"]
            proof = row["proof"][b]
            left = f'{proof["name"]} 第 {proof["slot"] + 1} 槽投影'
            right = "对应成品"
        width = 6 if layer else 8
        for key in keys:
            groups.setdefault(key, []).append(item)
        label = (f"#{j:03} · " if j < 384 else "") + f'V{row["v"]:04}'
        line = f"| {label} | {left} | {note(item, 0, width)} | {right} | {note(item, 1, width)} |"
        lines.append(line)
    summary = {}
    for name, group in groups.items():
        width = 6 if name.startswith("layers_") or name == "gaps" else 8
        summary[name] = [counts(group, k, width) for k in range(2)]
    return summary, "\n".join(lines) + "\n"


def run(name, visual, gallery="dpp_album"):
    album = c.local(c.BASE / c.name(gallery))
    root = c.local(c.BASE / visual)
    vis = read(root / "complete.json")
    check(root / "flags.json", vis["flags"])
    check(root / "plan.json", vis["plan"])
    plan = read(root / "plan.json")
    if (plan["model"] != qc.MANIFEST or plan["code"] != digest(qc.__file__)
            or tuple(plan["order"]) != qc.CODES):
        raise ValueError("Unknown screening policy")
    if "fields" in plan:
        from . import field_check

        check(field_check.__file__, plan["fields"])
        if plan["smoke"] or plan["prompts"] != [field_check.questions(v) for v in (False, True)]:
            raise ValueError("Unmatched field-wise screening")
    seal = read(album / "complete.json")
    check(album / "SHA256SUMS", seal["hashes"])
    signed = dict(line.split()[::-1] for line in (album / "SHA256SUMS").read_text().splitlines())
    if signed["complete.zip"] != plan["album"]:
        raise ValueError("Wrong album")
    check(album / "complete.zip", plan["album"])
    with ZipFile(album / "complete.zip") as archive:
        meta = qc.metadata(archive, seal)
    records = read(root / "flags.json")
    if (len(records) != vis["n"] or [r["job"] for r in records] != plan["tasks"]
            or sum(r["flags"] is not None for r in records) != vis["valid"]):
        raise ValueError("Wrong screen")
    result, notes = build(meta, records, gallery)
    dest = c.local(c.BASE / name)
    dest.mkdir(exist_ok=False)
    write(dest / "results.json", result)
    (dest / "review.md").write_text(notes, encoding="utf-8")
    write(dest / "complete.json", dict(
        album=plan["album"], n=vis["n"], valid=vis["valid"], screen=digest(root / "complete.json"),
        seconds=vis["seconds"], peak_mib=vis["peak_mib"], code=digest(__file__),
        summary=digest(dest / "results.json"), notes=digest(dest / "review.md"),
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", type=c.name)
    parser.add_argument("--visual", type=c.name, default="dpp_visual")
    parser.add_argument("--album", type=c.name, default="dpp_album")
    args = parser.parse_args()
    run(args.name, args.visual, args.album)
