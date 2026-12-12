#!/usr/bin/env python3
"""Pins Val 诊断。只读已生成的候选，只输出汇总上界，不导出逐图分配。

仓库根目录运行 python geoanon_ceiling.py --pool abc
依赖 Python 3.10+、NumPy、SciPy >= 1.9。--help 显示其他选项。
每张必须交一张图。优化约束为原坐标 TAR < 10%，新实验可同时约束 Top-1。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

MODELS = ("scratch", "pretrained", "emotieff", "poster", "pyfeat")
TAU = 0.3777791306581295
V1 = "geoanon_v1/paired"
V2 = "geoanon_v2/paired"
FULL = "geoanon_v1/full"
POOLS = {
    "ac": {V2: ("A_v1", "C_compatible")},
    "bc": {V2: ("B_random", "C_compatible")},
    "abc": {V2: ("A_v1", "B_random", "C_compatible")},
    "all50": {
        V2: ("A_v1", "B_random", "C_compatible"),
        V1: ("geoanon_donor", "cgan_v6", "controlnet"),
    },
    "full": {FULL: ("geoanon_null", "cgan_v6", "controlnet")},
}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def bit(a, shape, key):
    a = np.asarray(a)
    check(a.shape == shape and np.isin(a, (0, 1)).all(), f"请检查 {key}，应为 0/1，形状 {shape}")
    return a.astype(bool)


def classes(archive, count):
    columns = []
    for name in MODELS:
        p = archive[name + "_fer"]
        check(p.shape == (count, 7) and np.isfinite(p).all(), f"无效概率数组 {name}")
        columns.append(p.argmax(axis=1))
    return np.stack(columns, axis=1)


def index_paths(paths, reference):
    paths = [str(s) for s in paths]
    lookup = {str(p): i for i, p in enumerate(reference)}
    check(len(lookup) == len(reference), "原图路径不唯一")
    check(0 < len(paths) == len(set(paths)), "路径为空或重复")
    check(set(paths) <= lookup.keys(), "包含 Pins Val 归档之外的图片")
    return np.array([lookup[p] for p in paths], dtype=np.int64)


def archived(root, pool, ref_paths, ref_cls, ref_labels):
    expected = 2604 if pool == "full" else 50
    order = None
    cosines, agreements = [], []
    for subdir, names in POOLS[pool].items():
        folder = root / subdir
        meta = read(folder / "completion.json")
        summary = folder / "summary.csv"
        check(
            meta["samples"] == expected and abs(meta["threshold"] - TAU) < 1e-12,
            f"分母或阈值不符 {folder}",
        )
        check(
            hashlib.sha256(summary.read_bytes()).hexdigest() == meta["summary_sha256"],
            f"汇总哈希不符 {folder}",
        )
        with summary.open(encoding="utf-8-sig", newline="") as stream:
            rows = {r["run"]: r for r in csv.DictReader(stream)}
        with np.load(folder / "joint.npz", allow_pickle=False) as j:
            paths = j["paths"]
            check(paths.shape == (expected,), "路径数不符")
            check(
                hashlib.sha256("\n".join(paths).encode()).hexdigest()
                == meta["sample_order_sha256"],
                f"样本顺序指纹不符 {folder}",
            )
            if order is None:
                order = paths
            check(np.array_equal(paths, order), "候选组顺序不一致")
            ix = index_paths(paths, ref_paths)
            check(np.array_equal(j["labels"], ref_labels[ix]), "身份标签不一致")
            for name in names:
                row = rows[name]
                check(int(row["generation_failures"]) == 0, f"{name} 存在失败，先核对分母")
                cos = j[name + "_cosine"]
                check(cos.shape == (expected,) and np.isfinite(cos).all(), f"{name} 身份分数不符")
                with np.load(folder / "predictions" / (name + ".npz"), allow_pickle=False) as p:
                    check(
                        np.array_equal(p["paths"], paths)
                        and np.array_equal(p["labels"], j["labels"]),
                        f"{name} 路径或标签错位",
                    )
                    matched = classes(p, expected) == ref_cls[ix]
                values = [(cos >= TAU).mean(), *matched.mean(0)]
                recorded = [float(row[k]) for k in ("tar", *(m + "_ecr" for m in MODELS))]
                check(np.allclose(values, recorded, rtol=0, atol=1e-7), f"{name} 复算与汇总不符")
                print(
                    f"{name:18} Top-1 {float(row['top1']):6.2%}   TAR {values[0]:6.2%}   "
                    f"scratch {values[1]:6.2%}   五模型均值 {matched.mean():6.2%}"
                )
                cosines.append(cos)
                agreements.append(matched)
    cos = np.stack(cosines, axis=1)
    return cos >= TAU, np.stack(agreements, axis=1), np.ones(cos.shape, bool), None


def pilot(path, ref_paths, ref_cls):
    """新实验输入仅用 Val。valid 表示该候选能否纳入上界，绝不删除整行。"""
    with np.load(path, allow_pickle=False) as p:
        cos = p["cosine"]
        check(cos.ndim == 2 and min(cos.shape) > 0 and np.isfinite(cos).all(), "cosine 格式错误")
        n, k = cos.shape
        check(p["paths"].shape == (n,), "paths 格式错误")
        ix = index_paths(p["paths"], ref_paths)
        check(p["models"].tolist() == list(MODELS), f"模型顺序应为 {MODELS}")
        check(abs(float(p["threshold"].item()) - TAU) < 1e-12, "阈值与冻结标定不符")
        labels = p["pred_cls"]
        check(
            labels.shape == (n, k, 5) and np.isin(labels, np.arange(7)).all(), "pred_cls 格式错误"
        )
        ok = bit(p["valid"], (n, k), "valid")
        top = bit(p["top1_hit"], (n, k), "top1_hit") if "top1_hit" in p else None
        return cos >= TAU, labels == ref_cls[ix, None, :], ok, top


def bounds(tar, match, valid, top1=None):
    """按可行选项集合分组。整数变量只表示组内计数，无法输出每张图的选择。"""
    n, k = tar.shape
    check(n > 0 and k > 0, "候选池为空")
    tar = bit(tar, (n, k), "tar")
    match = bit(match, (n, k, 5), "match")
    valid = bit(valid, (n, k), "valid")
    missing = int((~valid.any(1)).sum())
    check(missing == 0, f"{missing}/{n} 张没有有效候选，全覆盖不可行。请检查失败或补充候选")
    top = bit(top1, (n, k), "top1_hit") if top1 is not None else np.zeros_like(tar)
    budget = (n - 1) // 10
    goal = (4 * n + 4) // 5
    options = np.stack((tar, top, match[:, :, 0], match.sum(axis=2)), axis=-1).astype(int)
    groups = Counter(
        tuple(sorted(set(map(tuple, row[mask].tolist()))))
        for row, mask in zip(options, valid, strict=True)
    )
    entries = np.array([option for group in groups for option in group])
    owner = np.repeat(np.arange(len(groups)), [len(g) for g in groups])
    counts = np.array(list(groups.values()))
    cols = np.arange(len(entries))
    membership = coo_matrix(
        (np.ones(len(entries)), (owner, cols)), shape=(len(groups), len(entries))
    ).tocsc()
    base = [
        LinearConstraint(membership, counts, counts),
        LinearConstraint(entries[:, :2].T, -np.inf, budget),
    ]

    def maximize(col, require_scratch=False):
        constraints = list(base)
        if require_scratch:
            constraints.append(LinearConstraint(entries[:, 2], goal, np.inf))
        fit = milp(
            -entries[:, col].astype(float),
            integrality=1,
            bounds=Bounds(0, counts[owner]),
            constraints=constraints,
            options={"mip_rel_gap": 0.0},
        )
        if fit.status == 2:
            return None
        if not fit.success:
            raise RuntimeError(fit.message)
        x = np.rint(fit.x).astype(int)
        totals = entries.T @ x
        check(
            (x >= 0).all()
            and np.array_equal(membership @ x, counts)
            and max(totals[:2]) <= budget
            and (not require_scratch or totals[2] >= goal)
            and abs(totals[col] + fit.fun) < 1e-5,
            "整数解核验失败",
        )
        return int(totals[col])

    s = maximize(2)
    votes = None if s is None else maximize(3)
    both = None if s is None or s < goal else maximize(3, True)
    return dict(
        n=n,
        k=k,
        budget=budget,
        goal=goal,
        scratch=s,
        votes=votes,
        both=both,
        unrestricted=int(np.where(valid, match.sum(2), -1).max(1).sum()),
        inevitable=int((tar | ~valid).all(1).sum()),
        no_scratch=int((~match[:, :, 0] | ~valid).all(1).sum()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path("outputs/reports/val"), help="Pins Val 报告根目录"
    )
    src = parser.add_mutually_exclusive_group()
    src.add_argument(
        "--pool",
        choices=tuple(POOLS),
        default="abc",
        help="ac / bc / abc 用 v2 结果，all50 合并六组，full 用 v1 全量三组",
    )
    src.add_argument("--pilot", type=Path, help="新实验 Val NPZ，字段说明见配套方案")
    args = parser.parse_args()
    history = args.root / "m3_external_v2"
    orig = history / "predictions/pins_val.npz"
    expected = read(history / "completion.json")["product_sha256"]["predictions/pins_val.npz"]
    check(hashlib.sha256(orig.read_bytes()).hexdigest() == expected, "原图预测归档指纹不符")
    with np.load(orig, allow_pickle=False) as ref:
        paths = ref["paths"]
        original = classes(ref, len(paths))
        if args.pilot:
            data = pilot(args.pilot, paths, original)
        else:
            data = archived(args.root, args.pool, paths, original, ref["labels"])
    out = bounds(*data)
    n = out["n"]
    print(f"\n仅 Val 理论上界 | {n} 张 × {out['k']} 个候选 | 每张必须交一张")
    print(
        f"原坐标配对 TAR < 10% 允许至多 {out['budget']} 张通过。"
        f"其中 {out['inevitable']} 张无论如何都会通过。"
    )
    if data[-1] is not None:
        print("同时约束身份 Top-1 < 10%。")
    else:
        print("没有逐图 Top-1 命中位，未约束 Top-1。")
    print(f"scratch 无任何候选保持原判的有 {out['no_scratch']} 张。")
    print(
        f"完全放宽隐私约束，scratch / 五模型均值各自的上界为 "
        f"{1 - out['no_scratch'] / n:.2%} / {out['unrestricted'] / (5 * n):.2%}。"
    )
    if out["scratch"] is None:
        print("在这个候选池中，隐私约束本身已不可行。")
        return
    print(f"隐私约束下单独最大化 scratch ECR    {out['scratch']}/{n} = {out['scratch'] / n:.2%}")
    print(
        f"隐私约束下单独最大化五模型平均 ECR   {out['votes']}/{5 * n} = "
        f"{out['votes'] / (5 * n):.2%}"
    )
    if out["both"] is None:
        print(f"scratch ECR ≥ 80% 需 {out['goal']} 张，当前候选不足。")
    else:
        print(f"要求 scratch ≥ 80% 时，五模型平均 ECR 最高 {out['both'] / (5 * n):.2%}。")
    print("单项上界可能对应不同选法。结果只用于诊断，不可作为方法成绩。")


if __name__ == "__main__":
    main()
