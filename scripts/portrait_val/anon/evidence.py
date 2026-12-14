"""Post-seal cross-checks and descriptive statistics. Never imported by generation."""

import argparse
from itertools import combinations

import numpy as np
from PIL import Image

from .. import direct384 as direct
from .. import guided384 as guided
from ..gallery_guided384 import B_SEAL
from ..motion_metrics import Paired, estimate
from ..protocol import check, digest, load_png, read, write
from . import contract as c

GUIDED = "e8d3bf55b449ddd0469150ddea19d0e7964305f7710d911a27e8c2d83b57b921"


def read_seals(runs):
    """Bind every gallery and analysis to exactly the rows and hashes that were scored."""
    _, _, rows = direct.inputs()
    check(direct.REPORT / "frozen.json", B_SEAL)
    for filename, sha in read(direct.REPORT / "frozen.json").items():
        check(direct.REPORT / filename, sha)
    earlier = read(direct.REPORT / "selection.json")["items"]
    direct.validate(rows, earlier)
    if read(direct.REPORT / "plan.json")["random32"] != direct.RANDOM:
        raise ValueError("Random order drift")
    check(guided.REPORT / "evaluation/completion.json", GUIDED)
    other = guided.sealed(rows)
    series = dict(A=earlier, B=earlier, C0=other, C1=other)
    locks = dict(guided=GUIDED)
    reports = {}
    if not runs or len(set(runs)) != len(runs):
        raise ValueError("Expected ordered run names")
    for run in runs:
        plan, records = c.sealed(run, rows)
        for arm in plan["arms"]:
            if arm in series:
                raise ValueError("Duplicate column")
            series[arm] = records
        folder = c.BASE / run / "evaluation"
        seal = read(folder / "completion.json")
        if seal["previous"] != locks:
            raise ValueError("Previous assessment changed")
        check(folder.parent / "frozen.json", seal["frozen"])
        for file, sha in seal["sha256"].items():
            check(folder / file, sha)
        locks[run] = digest(folder / "completion.json")
        report = read(folder / "results.json")
        if report["columns"] != list(series):
            raise ValueError("Changed arm order")
        for prior in reports.values():
            for key, vals in prior["metrics"].items():
                if any(report["metrics"][key][k] != v for k, v in vals.items()):
                    raise ValueError("Recomputed interval differs from previous seal")
        reports[run] = report
    with np.load(folder / "predictions.npz") as z:
        data = {
            k: z[k]
            for k in (
                "paths",
                "columns",
                "png_sha256",
                "models",
                "original_classes",
                "labels",
                "weights",
                "threshold",
                "cosine",
                "top1_hit",
                "top5_hit",
                "pred_cls",
                "au",
                "original_au",
                "features",
                "original_features",
            )
        }
    np.testing.assert_array_equal(data["columns"], list(series))
    np.testing.assert_array_equal(data["paths"], [r["input"] for r in rows])
    for j, (key, items) in enumerate(series.items()):
        np.testing.assert_array_equal(data["png_sha256"][:, j], [t[key]["sha256"] for t in items])
    verify_points(data, report)
    return rows, series, data, reports, locks


def verify_points(d, report):
    """Parallel calculation with direct weighted denominators instead of cluster aggregation."""
    truth = d["original_classes"]
    agree = d["pred_cls"] == truth[:, None, :]
    y = truth[:, 0]
    names = report["classes"]
    w = d["weights"]
    if len(w) != 384 or not np.isclose(w.sum(), 2604) or len(np.unique(d["labels"])) != 102:
        raise ValueError("Incorrect population weights or identities")
    np.testing.assert_array_equal(d["models"], report["models"])
    ua = d["features"].astype(float)
    ub = d["original_features"].astype(float)[:, None]
    cosine = (ua * ub).sum(-1) / (np.linalg.norm(ua, axis=-1) * np.linalg.norm(ub, axis=-1))
    np.testing.assert_allclose(cosine, d["cosine"], rtol=0, atol=2e-6)
    for j, key in enumerate(report["columns"]):
        main = agree[:, j, 0]
        each = {k: np.average(main, weights=w * (y == i)) for i, k in enumerate(names)}
        points = dict(
            **each,
            **dict(zip(report["models"], np.average(agree[:, j], axis=0, weights=w), strict=True)),
            top1=np.average(d["top1_hit"][:, j], weights=w),
            top5=np.average(d["top5_hit"][:, j], weights=w),
            tar=np.average(d["cosine"][:, j] >= report["threshold"], weights=w),
            cosine=np.average(d["cosine"][:, j], weights=w),
            nonneutral=np.average(main, weights=w * (y != names.index("neutral"))),
            scratch_macro=np.mean(list(each.values())),
            mean_ecr=np.average(agree[:, j].mean(-1), weights=w),
            pyfeat_au=np.average(abs(d["au"][:, j] - d["original_au"]).mean(-1), weights=w),
        )
        for metric, value in points.items():
            np.testing.assert_allclose(
                value, report["metrics"][metric][key]["mean"], atol=1e-10, rtol=0
            )
    for i, j in combinations(range(len(report["columns"])), 2):
        change = report["transitions"][report["columns"][j] + "-" + report["columns"][i]]["all"]
        a, b = agree[:, i, 0], agree[:, j, 0]
        if change["rescued"] != int((~a & b).sum()) or change["lost"] != int((a & ~b).sum()):
            raise ValueError("Incorrect transition count")


def summary(values):
    a = np.asarray(values, float)
    if not np.isfinite(a).all():
        raise ValueError("Nonfinite diagnostic")
    return dict(
        mean=float(a.mean()),
        p50=float(np.median(a)),
        p95=float(np.percentile(a, 95)),
        max=float(a.max()),
    )


def outcomes(d, report):
    """Joint endpoints and raw failure transitions. Use the same paired identity draws."""
    keys = report["columns"]
    boot = Paired(d["labels"], d["weights"])
    tar = d["cosine"] >= report["threshold"]
    main = d["pred_cls"][:, :, 0] == d["original_classes"][:, 0, None]
    joint = main & ~tar & ~d["top1_hit"]
    both = {k: boot.ratio(joint[:, j]) for j, k in enumerate(keys)}
    intervals = {k: estimate(v) for k, v in both.items()}
    changes = {}
    for i, j in combinations(range(len(keys)), 2):
        label = keys[j] + "-" + keys[i]
        intervals[label] = estimate(both[keys[j]] - both[keys[i]])
        a, b = tar[:, i], tar[:, j]
        changes[label] = dict(
            both_pass=int((a & b).sum()),
            stopped_matching=int((a & ~b).sum()),
            began_matching=int((~a & b).sum()),
            both_rejected=int((~a & ~b).sum()),
        )
    classes = {}
    for i, k in enumerate(report["classes"]):
        take = d["original_classes"][:, 0] == i
        classes[k] = dict(
            n=int(take.sum()),
            identities=len(np.unique(d["labels"][take])),
            weight=float(d["weights"][take].sum()),
        )
    return dict(classes=classes, private_and_retained=intervals, verification_pairs=changes)


def pixels(rows, series):
    """Track support, clipping, and geometric failures without scoring any new images."""
    info = {}
    for col in ("B", "B1", "B2", *list(series)[6:]):
        records = series[col]
        stats = []
        for r, t in zip(rows, records, strict=True):
            x = direct.canvas(r)[0]
            y = load_png(t[col]["png"], t[col]["sha256"])
            mask = t["mask"]
            check(mask["png"], mask["sha256"])
            alpha = np.array(Image.open(mask["png"]))
            if not np.array_equal(x[alpha == 0], y[alpha == 0]):
                raise ValueError("Scene drift")
            black = (y == 0).all(2) & (x != 0).any(2)
            white = (y == 255).all(2) & (x != 255).any(2)
            stats.append(
                dict(
                    outside=int((alpha == 0).sum()),
                    opaque=int((alpha == 255).sum()),
                    changed=int((y != x).any(2).sum()),
                    black=int(black.sum()),
                    white=int(white.sum()),
                )
            )
        info[col] = {
            k: dict(
                **summary([s[k] for s in stats]),
                sum=sum(s[k] for s in stats),
                worst=int(np.argmax([s[k] for s in stats])),
            )
            for k in stats[0]
        }
        if "audit" in records[0]:
            for key in ("coverage", "donor_gap", "beyond_oval", "draft_mae", "draft_p99", "rms"):
                if all(key in t["audit"] for t in records):
                    info[col][key] = summary([t["audit"][key] for t in records])
    return info


def main(runs):
    rows, series, data, reports, locks = read_seals(runs)
    report = reports[runs[-1]]
    result = outcomes(data, report)
    result.update(
        verified=locks,
        timing={k: v for r in reports.values() for k, v in r["timing"].items()},
        pixels=pixels(rows, series),
        code=digest(__file__),
    )
    dest = c.local(c.BASE / runs[-1] / "diagnostics.json")
    write(dest, result)
    print("Independently verified", report["columns"], "diagnostics", digest(dest))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=c.name)
    main(ap.parse_args().runs)
