"""A small, controlled ScoutOld and Draw16 contact book from already scored images."""

import argparse
import csv
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .. import direct384 as direct
from ..anon import contract as c
from ..anon import four
from ..motion_metrics import Paired, estimate
from ..protocol import check, digest, write
from . import album, cases, diagnose, draw16_score, report, sources

AUDIT = ["ScoutOld", "Draw16"]
COLUMNS = ["Original", "Dplus", *AUDIT]


def compare_row(row, old, chosen, expected):
    if (old["full_index"] != chosen["full_index"] or old["input"] != chosen["input"]
            or len(old["proposals"]) != chosen["size"]):
        raise ValueError("Different input or budget")
    slot = chosen["choices"]["ScoutOld"]
    if not 0 <= slot < len(old["proposals"]):
        raise ValueError("Winner outside the shortlist")
    records = old["proposals"]
    item = records[slot]
    if (item["sha256"] != expected or item["sha256"] != chosen["ScoutOld"]["sha256"]
            or item["proxy"] != chosen["ScoutOld"]["proxy"]):
        raise ValueError("ScoutOld output changed")
    left = dict(name="原预筛", choices={"ScoutOld": slot},
                records=[dict(t, fill=album.eye_fill(t)) for t in records])
    right, = row["pools"]
    if set(right["choices"]) != {"Draw16"}:
        raise ValueError("Expected one constrained shortlist")
    return dict(
        arms=dict(row["arms"], ScoutOld=item),
        winners=dict(row["winners"], ScoutOld=item["proxy"]),
        pools=[left, dict(right, name="限 16 人预筛")],
    )


def groups(rows, data):
    np.testing.assert_array_equal(data["columns"], COLUMNS[1:])
    for i, v in cases.HISTORICAL.items():
        if rows[i]["full_index"] != v:
            raise ValueError("Wrong historical case order")
    rng = np.random.default_rng(42)
    result = {"历史七例": list(cases.HISTORICAL), "开发集随机 32": list(direct.RANDOM)}
    if len(rows) == 2604:
        order = np.argsort(data["full_index"])
        result["全量随机 32"] = order[rng.choice(2604, 32, replace=False)].tolist()
    y = data["original_classes"][:, 0]
    for k, label in cases.DIFFICULT.items():
        ids = np.flatnonzero(y == report.CLASSES.index(k))
        result[label] = rng.permutation(ids)[:8].tolist()
    keep = data["pred_cls"][:, :, 0] == y[:, None]
    joint = keep & ~data["top1_hit"] & (data["cosine"] < report.TAU)
    for label, flag in (("主表情", keep), ("同图三项", joint)):
        for key, a, b in (("救回", 2, 1), ("丢失", 1, 2)):
            ids = np.flatnonzero(flag[:, a] & ~flag[:, b])
            result[label + key + " · 相对 ScoutOld"] = rng.permutation(ids)[:12].tolist()
    return {k: v for k, v in result.items() if v}


def teacher_rows(data, masks):
    """Paired percentage changes use the same identities for each comparison."""
    labels = data["original_classes"][:, 0]
    kept = data["pred_cls"][:, :, 0] == labels[:, None]
    private = (data["cosine"] < report.TAU) & ~data["top1_hit"]
    boot = Paired(data["labels"], data["weights"])
    for tag, mask in masks.items():
        for metric, v in (("ecr", kept), ("joint", kept & private)):
            changes = [boot.ratio(col, mask) for col in v.T]
            a, b, t = changes
            for name, value in zip(COLUMNS[1:], changes, strict=True):
                z = estimate(value)
                yield [tag, metric, int(mask.sum()), name, z["mean"], *z["ci95"]]
            for name, baseline in zip(COLUMNS[1:3], (a, b), strict=True):
                z = estimate(t - baseline)
                yield [tag, metric, int(mask.sum()), "Draw16-" + name, z["mean"], *z["ci95"]]


def summaries(root, data, panels):
    """Include only group aggregates in the portable post-score audit."""
    goals = root / "goals.csv"
    strata = root / "teachers.csv"
    with goals.open("x") as f:
        w = csv.writer(f)
        w.writerow(["n", "arm", "point", "valid", *range(8)])
        for panel in panels:
            for name, vals in report.goals(panel, COLUMNS[1:]).items():
                w.writerow([len(panel["labels"]), name, vals["point"], vals["valid"],
                            *vals["histogram"]])
    info = diagnose.source_info("dpp_sources", data["full_index"])
    with strata.open("x") as f:
        w = csv.writer(f)
        w.writerow(["group", "metric", "n", "arm", "value", "lo", "hi"])
        w.writerows(teacher_rows(data, diagnose.strata(info)))
    return [goals, strata]


def run(name, full):
    os.umask(0o077)
    roster, original = sources.rows()
    sets = [("dpp_draw_eval", "dpp_route_eval", "dev", original[:384])]
    if full:
        sets.append(("dpp_draw_full", "dpp_route_full", "more", original[384:]))
    entries, pairs, seals = [], [], {}
    for arm, base, part, src in sets:
        for root in (arm, base):
            seals[root] = digest(c.BASE / root / "evaluation/completion.json")
        rows, _ = album.cases_for(arm, src)
        comparison = draw16_score.reference_pair(report.verified(base), report.verified(arm))
        pairs.append(comparison)
        old = four.rows("dpp_scout_" + part)
        selected = four.rows("dpp_route_" + part)
        for j, trio in enumerate(zip(rows, old, selected, strict=True)):
            entries.append(compare_row(*trio, comparison[0]["png_sha256"][j, 1]))
    panels = [report.verify(*p) for p in pairs]
    data = pairs[0][0]
    if full:
        data, _, ordered = report.merge(*pairs, roster)
        panels.append(ordered)
    np.testing.assert_array_equal(
        data["full_index"], [r["full_index"] for r in original[:len(entries)]],
    )
    sections = groups(original[:len(entries)], data)
    keep = sorted({i for group in sections.values() for i in group})
    dest = c.local(c.BASE / name)
    dest.mkdir(exist_ok=False)
    root = c.local(dest / "album")
    root.mkdir()
    for folder in ("images", "detail", "candidates"):
        (root / folder).mkdir()
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [(i, pool.submit(album.render, root, original[i], entries[i], COLUMNS, AUDIT))
                for i in keep]
        info = {i: job.result() for i, job in jobs}
    meta = dict(
        names=COLUMNS, titles=dict(cases.TITLES, Draw16="D++ · 原 16 人内预筛"),
        short=dict(album.SHORT, Draw16="Draw16"), audit=AUDIT, focus=AUDIT[0], fast=AUDIT[1],
        groups=sections, rows=info, note="原 16 人内预筛 · " + ("全量抽样" if full else "开发集"),
    )
    (root / "index.html").write_text(album.page(meta))
    album.contact(root, meta)
    tables = summaries(root, data, panels)
    package = album.package(root, "review.zip", meta, [root / "historical.png", *tables])
    for run, sha in seals.items():
        check(c.BASE / run / "evaluation/completion.json", sha)
    write(dest / "complete.json", dict(
        n=len(entries), compact=len(keep), inputs=seals, code=digest(__file__),
        index=digest(root / "index.html"), export=digest(package),
        tables={p.name: digest(p) for p in tables}, viewer=digest(album.TEMPLATE),
        builder=digest(album.__file__), sources=digest(c.BASE / "dpp_sources/complete.json"),
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", type=c.name)
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    run(args.name, args.full)
