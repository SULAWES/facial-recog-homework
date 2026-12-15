"""Post-seal attribution for the 384-image crossed D+ control."""

import argparse
from collections import Counter

import numpy as np

from ..motion_metrics import Paired, estimate
from ..protocol import digest, read, write
from . import contract as c
from . import crossed, evidence, gallery

LABELS = {
    "ZeroRank": "关闭残差 · 重新选代理",
    "ZeroGiven": "关闭残差 · 固定 D+ 代理",
    "AdaptGiven": "启用残差 · 固定无残差代理",
}


def effects(arms):
    """Return paired contrasts before computing any percentile endpoints."""
    zz, za, az = (arms[name] for name in crossed.ARMS)
    aa = arms["Dplus"]
    return dict(
        total=aa - zz,
        render_at_zero=az - zz,
        render_at_learned=aa - za,
        switch_if_zero=za - zz,
        switch_if_learned=aa - az,
        interaction=(aa - za) - (az - zz),
    )


def contrasts(data, report):
    boot = Paired(data["labels"], data["weights"])
    y = data["original_classes"][:, 0]
    groups = [y == i for i in range(len(report["classes"]))]
    neutral = report["classes"].index("neutral")
    metrics = {}
    for key in (*crossed.ARMS, "Dplus"):
        j = report["columns"].index(key)
        same = data["pred_cls"][:, j] == data["original_classes"]
        main = same[:, 0]
        values = dict(
            scratch=boot.ratio(main),
            scratch_macro=np.mean([boot.ratio(main, g) for g in groups], axis=0),
            nonneutral=boot.ratio(main, y != neutral),
            mean_ecr=boot.ratio(same.mean(1)),
            pyfeat_au=boot.ratio(abs(data["au"][:, j] - data["original_au"]).mean(1)),
            tar=boot.ratio(data["cosine"][:, j] >= report["threshold"]),
            top1=boot.ratio(data["top1_hit"][:, j]),
        )
        for name, draws in values.items():
            ref = report["metrics"][name][key]
            if estimate(draws) != ref:
                raise ValueError("Official point or interval changed")
            metrics.setdefault(name, {})[key] = draws
    out = {}
    for name, arms in metrics.items():
        delta = effects(arms)
        if estimate(-delta["total"]) != report["metrics"][name]["ZeroRank-Dplus"]:
            raise ValueError("End-to-end comparison drift")
        out[name] = {k: estimate(v) for k, v in delta.items()}
    return out


def same_images(data, report, rows):
    """When both methods pick the same slot, the crossed files must coincide."""
    same = np.array([row["zero_slot"] == row["learned_slot"] for row in rows])
    result = {}
    for first, second in [("ZeroRank", "ZeroGiven"), ("AdaptGiven", "Dplus")]:
        i, j = (report["columns"].index(k) for k in (first, second))
        hashes = data["png_sha256"]
        fixed = data["cosine"] >= report["threshold"]
        np.testing.assert_array_equal(hashes[same, i], hashes[same, j])
        result[first] = dict(
            n=int(same.sum()),
            classifications=int(
                np.count_nonzero(data["pred_cls"][same, i] != data["pred_cls"][same, j])
            ),
            fixed=int(np.count_nonzero(fixed[same, i] != fixed[same, j])),
            top1=int(np.count_nonzero(data["top1_hit"][same, i] != data["top1_hit"][same, j])),
        )
    return result


def summarize(runs):
    _, series, data, reports, locks = evidence.read_seals(runs)
    root = c.local(c.BASE / runs[-1])
    plan = read(root / "plan.json")
    parent = c.local(c.BASE / runs[-2])
    if (
        plan["arms"] != crossed.ARMS
        or plan["parent"] != runs[-2]
        or plan["frozen"] != digest(parent / "frozen.json")
        or plan["code"] != digest(crossed.__file__)
    ):
        raise ValueError("Unrelated crossed control")
    report = reports[runs[-1]]
    rows = series["ZeroRank"]
    checks = [v for item in rows for v in item["replay"]]
    uses = Counter(t["zero_proxy"] for t in rows)
    result = dict(
        code=digest(__file__),
        verified=locks,
        contrasts=contrasts(data, report),
        equal_picks=same_images(data, report, rows),
        replay=dict(
            n=len(checks),
            identical=sum(t["max"] == 0 for t in checks),
            max=max(t["max"] for t in checks),
            mean=float(np.mean([t["mean"] for t in checks])),
        ),
        zero_proxies=len(uses),
        max_use=max(uses.values()),
    )
    write(root / "contrasts.json", result)
    print("Verified crossed ablation", result["replay"], result["equal_picks"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("report", "gallery"))
    parser.add_argument("runs", type=c.name, nargs="+")
    args = parser.parse_args()
    if args.stage == "report":
        summarize(args.runs)
    else:
        # Register additional labels only in this isolated gallery process.
        gallery.NAMES.update(LABELS)
        gallery.build(args.runs, c.local(c.BASE / args.runs[-1] / "gallery"))
