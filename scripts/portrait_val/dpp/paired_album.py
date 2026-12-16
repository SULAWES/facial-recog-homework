"""Keep the full one-factor visual comparison and its sealed images on the compute host."""

import argparse
import csv
import os
import shutil
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from ..anon import contract as c
from ..motion_metrics import Paired, estimate
from ..protocol import check, digest, read, write
from . import album, cases, movement, rank, report, review, sources

SHORT = {k: "自适应 · " + album.SHORT[k] for k in rank.STANDARD}
SHORT.update({"Fixed" + k: "固定 · " + album.SHORT[k] for k in rank.STANDARD})
COLUMNS = ["Original", "Dplus", *SHORT]
README = """ANONTOKYO D++ · 同一批 16 个代理，两套语义权重

请在受控环境下解压全部内容，打开 index.html。图册含可识别的原图，禁止公开分享。
默认对比原图、D+、自适应语义的 Legacy 与固定语义的 FixedLegacy。可切换到其余对照。
开发行号 #、完整有效 Val 行号 V 和代理号 P 都从零开始。可以按左右键翻图，空格显示眼口。
两套候选按相同的代理顺序排列。只含标准 16 个成品。Same 是事后的历史代理对照。
表情和三项救回、丢失仅供事后观察。完整统计按 2,604 张等权汇总。
"""


def paired_row(main, fixed):
    combined = dict(arms={}, winners={}, pools=[])
    expected = None
    for prefix, source in (("", main), ("Fixed", fixed)):
        pool, = [p for p in source["pools"] if "Legacy" in p["choices"]]
        records = pool["records"][:16]
        ids = [t["proxy"] for t in records]
        if len(set(ids)) != 16 or (expected is not None and ids != expected):
            raise ValueError("Not a matched sequence of sixteen proxies")
        expected = ids
        choices = {}
        for k in rank.STANDARD:
            slot = pool["choices"][k]
            candidate = source["arms"][k]
            if (not 0 <= slot < 16 or candidate["sha256"] != records[slot]["sha256"]
                    or candidate["proxy"] != ids[slot]):
                raise ValueError("Wrong winner slot")
            key = prefix + k
            combined["arms"][key] = candidate
            combined["winners"][key] = candidate["proxy"]
            choices[key] = slot
        combined["pools"].append(dict(
            name="固定语义" if prefix else "自适应语义", records=records, choices=choices,
        ))
    return combined


def load(table, baseline, control):
    records = []
    for name, start, stop in ((baseline, 0, 384), (control, 384, 2604)):
        rows, scored = album.cases_for(name, table[start:stop])
        records.extend(rows)
        if len(rows) != stop - start:
            raise ValueError("Wrong population size")
        expected = [r["full_index"] for r in table[start:stop]]
        np.testing.assert_array_equal(scored["full_index"], expected)
    return records


def append_changes(groups, short, subset, before, after, title):
    rng = np.random.default_rng(42)
    for name, mask in (("救回", ~before & after), ("丢失", before & ~after)):
        subset_ids = rng.permutation(np.flatnonzero(mask)).tolist()
        if subset_ids:
            groups[title + name] = subset_ids
            short[title + name] = subset_ids[:12]
            subset.append(subset_ids[0])


def events(panel):
    keys = list(panel["columns"])
    y = panel["original_classes"][:, 0]
    keep = y[:, None] == panel["pred_cls"][:, :, 0]
    joint = keep & (panel["cosine"] < report.TAU) & ~panel["top1_hit"]
    return {name: (keep[:, j], joint[:, j]) for j, name in enumerate(keys)}


def highlight(groups, compact, audit, first, other):
    for arm in ("Same", "Legacy"):
        for j, title in enumerate(("表情", "三项")):
            append_changes(groups, compact, audit, first[arm][j], other[arm][j],
                           album.SHORT[arm] + " · 固定相对自适应 · " + title)


def action_table(path, left, right, labels, weights, y):
    e, valid, _ = movement.regional(left)
    f, good, _ = movement.regional(right)
    boot = Paired(labels, weights)
    masks = {"all": np.ones(len(y), bool),
             "hard": np.isin(y, [report.CLASSES.index(k) for k in report.HARD])}
    with path.open("x") as stream:
        writer = csv.writer(stream)
        writer.writerow(["group", "arm", "metric", "n", "adaptive", "fixed", "delta", "lo", "hi"])
        for arm in rank.STANDARD:
            i, j = (x["columns"].tolist().index(arm) for x in (left, right))
            for key in ("fixed.EAR", "fixed.iris", "fixed.brows", "fixed.nose", "fixed.mouth",
                        "native.EAR", "native.iris", "blend.combined"):
                for group, mask in masks.items():
                    use = mask if key.startswith("fixed.") else mask & valid & good
                    a, b = boot.ratio(e[key][:, i], use), boot.ratio(f[key][:, j], use)
                    change = estimate(b - a)
                    writer.writerow([group, arm, key, int(use.sum()), a[0], b[0],
                                     change["mean"], *change["ci95"]])


def reuse_table(path, rows, panel):
    names = list(panel["columns"])
    with path.open("x") as stream:
        writer = csv.writer(stream)
        writer.writerow(["arm", "same", "other", "effective", "largest", "at_least_half"])
        for k in rank.STANDARD:
            proxies = np.array([r["winners"]["Fixed" + k] for r in rows])
            hit = panel["cosine"][:, names.index(k)] >= report.TAU
            stats = review.exposure(panel["labels"], proxies, hit)
            writer.writerow(["Fixed" + k, stats["same"]["fraction"], stats["other"]["fraction"],
                             stats["effective"], stats["largest"], stats["at_least_half"]])


def joined(dev, more):
    a, b = (report.verified(k)[0] for k in (dev, more))
    np.testing.assert_array_equal(a["columns"], b["columns"])
    out = {k: np.concatenate([a[k], b[k]]) for k in (
        "paths", "full_index", "labels", "original_classes", "pred_cls", "cosine", "top1_hit",
    )}
    return dict(out, columns=a["columns"])


def run(name, paired):
    os.umask(0o077)
    counts = c.local(c.BASE / paired / "evaluation")
    stamp = read(counts / "complete.json")
    for key, value in stamp["sha256"].items():
        check(counts / key, value)
    runs = ("dpp_dev", "dpp_full", "dpp_fixed_eval", "dpp_fixed_full")
    if set(stamp["inputs"]) != set(runs):
        raise ValueError("Unknown ablation runs")
    for key, value in stamp["inputs"].items():
        check(c.BASE / key / "evaluation/completion.json", value)
    _, original = sources.rows()
    first, second = joined(*runs[:2]), joined(*runs[2:])
    for key in ("paths", "full_index", "labels", "original_classes"):
        np.testing.assert_array_equal(first[key], second[key])
    rows = [paired_row(a, b) for a, b in zip(
        load(original, *runs[:2]), load(original, *runs[2:]), strict=True,
    )]
    active = ["dpp_act_dev", "dpp_act_more"]
    control = ["dpp_fixed_act_dev", "dpp_fixed_act_more"]
    traces = {k: digest(c.BASE / k / "evaluation/complete.json")
              for k in ["dpp_act_base", *active, *control]}
    left, labels, weights, y = movement.matched("dpp_act_base", active)
    right, ids, w, cls = movement.matched("dpp_act_base", control)
    for a, b in ((labels, ids), (labels, first["labels"]), (weights, w), (y, cls),
                 (y, first["original_classes"][:, 0]), (left["visible"], right["visible"]),
                 (left["full_index"], right["full_index"]), (weights, np.ones(2604))):
        np.testing.assert_array_equal(a, b)
    groups, compact, audit = cases.index(original, second, right, "Legacy", "Same")

    def rename(group):
        output = {}
        for title, subset in group.items():
            for arm in ("Legacy", "Same"):
                title = title.replace(cases.TITLES[arm], SHORT["Fixed" + arm] + " 对 D+")
            if title.startswith("眼部误差"):
                title = "固定 · 旧排序 对 D+ · " + title
            output[title] = subset
        return output

    groups, compact = rename(groups), rename(compact)
    highlight(groups, compact, audit, events(first), events(second))
    audit = list(dict.fromkeys(audit))
    issues = album.coverage_groups(rows, groups, compact, audit)
    dest = c.local(c.BASE / name)
    root = c.local(dest / "album")
    dest.mkdir(exist_ok=False)
    root.mkdir()
    for folder in ("images", "detail", "candidates"):
        (root / folder).mkdir()
    info = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for start in range(0, 2604, 32):
            jobs = {i: pool.submit(album.render, root, original[i], rows[i], COLUMNS,
                                   ["Legacy", "FixedLegacy"])
                    for i in range(start, min(start + 32, 2604))}
            info.update({i: job.result() for i, job in jobs.items()})
            if not start % 256:
                print("Rendered", len(info), 2604)
    titles = {**cases.TITLES, **SHORT}
    shared = dict(names=COLUMNS, titles=titles, short=SHORT, audit=["Legacy", "FixedLegacy"],
                  focus="Legacy", fast="FixedLegacy")
    all_meta = dict(**shared, note="语义对照 · 完整 Val", groups=groups, rows=info)
    ids = sorted({i for group in compact.values() for i in group})
    few = dict(**shared, note="语义对照 · 精选", groups=compact, rows={i: info[i] for i in ids})
    (root / "index.html").write_text(album.page(all_meta))
    (root / "README.txt").write_text(README)
    album.contact(root, all_meta)
    action_table(root / "action.csv", left, right, labels, weights, y)
    reuse_table(root / "reuse.csv", rows, second)
    tables = ["summary.csv", "paired.csv", "confusion.csv", "changes.csv", "goals.csv"]
    for filename in tables:
        shutil.copyfile(counts / "census" / filename, root / filename)
    files = [root / k for k in ["README.txt", "historical.png", "action.csv", "reuse.csv", *tables]]
    both = [album.package(root, "review.zip", few, files),
            album.package(root, "complete.zip", all_meta, files)]
    with (dest / "SHA256SUMS").open("x") as stream:
        for k in both:
            stream.write(f"{digest(k)}  {k.name}\n")
    write(dest / "complete.json", dict(
        full=len(rows), compact=len(ids), candidates=len(audit),
        paired=digest(counts / "complete.json"),
        issues=issues, hashes=digest(dest / "SHA256SUMS"), index=digest(root / "index.html"),
        motion=traces, action=digest(root / "action.csv"), reuse=digest(root / "reuse.csv"),
        code=digest(__file__), viewer=digest(album.TEMPLATE), builder=digest(album.__file__),
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", type=c.name)
    parser.add_argument("--paired", type=c.name, default="dpp_fixed_census")
    cv2.setNumThreads(1)
    args = parser.parse_args()
    run(args.name, args.paired)
