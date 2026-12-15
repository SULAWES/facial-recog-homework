"""Report matched fixed pairs with separate random and diagnostic denominators."""

import argparse
import csv

import numpy as np

from ..anon import contract as c
from ..motion_metrics import Paired, estimate
from ..protocol import check, digest, read, write
from . import archive as a
from . import files, score

ARMS = score.ARMS
PRIMARY = ("ecr", "top1", "tar", "joint", "miss", "either")
EXTRA = ("cosine", "mean_ecr", "luma", "chroma")


def events(data):
    """Recompute events with independent dot products over all gallery classes."""
    seen = data["detected"]
    valid = data["valid"]
    n, width = valid.shape
    if width != 3 or not valid[:, :2].all() or seen[~valid].any():
        raise ValueError("Invalid source or failure record")

    def unit(x):
        x = x.astype(np.float64)
        norms = np.sqrt(np.einsum("...k,...k->...", x, x))
        if (norms <= 1e-10).any() or not np.isfinite(norms).all():
            raise ValueError("Bad verification vector")
        return x / norms[..., None]

    i, j = np.where(valid)
    feat = unit(data["features"][i, j])
    gallery = unit(data["gallery"])
    cos = np.einsum("nd,nd->n", feat, unit(data["original_features"][i]))
    rank = np.einsum("nd,kd->nk", feat, gallery).argmax(1)
    np.testing.assert_allclose(cos, data["cosine"][i, j], atol=1e-10, rtol=1e-10)
    np.testing.assert_array_equal(rank == data["labels"][i], data["top1_hit"][i, j])
    cls = np.stack([data[k].argmax(-1) for k in data["models"]], axis=-1)
    np.testing.assert_array_equal(cls, data["pred_cls"])
    np.testing.assert_array_equal(cls[:, 0, 0], data["original_classes"][:, 0])
    agree = cls == data["original_classes"][:, None, :]
    ecr = valid & agree[:, :, 0]
    top = valid & data["top1_hit"]
    tar = valid & (data["cosine"] >= data["threshold"])
    np.testing.assert_array_equal(tar[i, j], cos >= data["threshold"])
    return dict(
        ecr=ecr,
        top1=top,
        tar=tar,
        joint=ecr & ~top & ~tar,
        miss=valid & ~seen,
        either=top | tar,
        cosine=data["cosine"],
        mean_ecr=agree.mean(-1),
        luma=data["edges"][:, :, 0],
        chroma=data["edges"][:, :, 1],
    )


def group(data, ev, subset, weighted=False):
    n = int(subset.sum())
    labels = data["labels"][subset]
    boot = Paired(labels, data["weights"][subset] if weighted else np.ones(n))
    ok = data["valid"][subset]
    paired = {}
    counts = {}
    for j, name in enumerate(ARMS):
        counts[name] = dict(valid=int(ok[:, j].sum()), fail=int((~ok[:, j]).sum()))
    for metric in (*PRIMARY, *EXTRA):
        x = ev[metric][subset]
        # ECR and joint are always on all N. Unscorable outputs are reported
        # separately and never count as a privacy or expression success.
        mask = np.ones_like(ok) if metric in ("ecr", "joint") else ok
        draws = {}
        for j, name in enumerate(ARMS):
            if metric in PRIMARY:
                counts[name][metric] = int(x[:, j].sum())
            draws[name] = boot.ratio(np.where(mask[:, j], x[:, j], 0), mask[:, j])
        match = mask[:, 1] & mask[:, 2]
        diff = x[:, 2].astype(float) - x[:, 1].astype(float)
        result = {name: estimate(v) for name, v in draws.items()}
        result.update(
            E0_minus_Dplus=estimate(boot.ratio(np.where(match, diff, 0), match)),
            pairs=int(match.sum()),
        )
        if metric in PRIMARY:
            result.update(
                both=int((match & x[:, 1] & x[:, 2]).sum()),
                only_Dplus=int((match & (diff < 0)).sum()),
                only_E0=int((match & (diff > 0)).sum()),
            )
        paired[metric] = result
    return dict(n=n, identities=boot.n, counts=counts, metrics=paired)


def csv_table(path, records):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def detail(data, ev, items, refs):
    rows = []
    for i, (t, (r, _)) in enumerate(zip(items, refs, strict=True)):
        row = dict(
            index=f"{r['index']:03}",
            group=r["group"],
            full_index=r["full_index"],
            partner=r["partner"],
            slot_0based=r["slot"],
            historical_A=r["proxy"],
            calls=t["calls"],
            audit=t.get("audit", {}).get("method"),
            failure=t.get("reason"),
        )
        for j, name in enumerate(ARMS):
            ok = bool(data["valid"][i, j])
            row[name + "_class"] = data["classes"][data["pred_cls"][i, j, 0]] if ok else ""
            for k in (*PRIMARY, *EXTRA):
                row[name + "_" + k] = (
                    (int(ev[k][i, j]) if k in PRIMARY else float(ev[k][i, j])) if ok else ""
                )
        rows.append(row)
    return rows


def ledger(items, refs):
    rows = []
    for t, (r, _) in zip(items, refs, strict=True):
        audit = t.get("audit", {})
        stats = t.get("stats", {})
        row = dict(
            index=f"{r['index']:03}",
            group=r["group"],
            full_index=r["full_index"],
            partner=r["partner"],
            slot_0based=r["slot"],
            seed=r["seed"],
            source_rgb=r["rgb"]["source"],
            partner_sha=r["partner_sha"],
            partner_tile=r["rgb"]["partner"],
            dp_png=r["Dplus"]["sha256"],
            support_png=r["support"]["sha256"],
            calls=t["calls"],
            status="ok" if t["ok"] else "failed",
            reason=t.get("reason"),
        )
        for k in (
            "method",
            "source",
            "target",
            "source_l2",
            "source_max_error",
            "target_max_error",
            "live_identity_suffix",
            "live_identity_matches",
            "live_target_matches",
            "wrapper_source_max_error",
            "wrapper_target_max_error",
            "native_max_error",
            "native_mean_error",
            "native_area",
        ):
            row[k] = audit.get(k)
        for k in (
            "clipped_samples",
            "changed",
            "outside",
            "opaque",
            "direct_sum",
            "alpha_sum",
            "interior_native",
            "protected",
            "gap",
        ):
            row[k] = stats.get(k)
        for k in (
            "target",
            "raw",
            "native_mask",
            "network",
            "alpha",
            "projected_mask",
            "valid",
            "mix",
            "direct_detail",
            "final",
        ):
            row[k + "_png"] = t["files"].get(k + ".png")
        rows.append(row)
    return rows


def tables(folder, groups):
    rows = []
    paired = []
    for key, g in groups.items():
        for arm, count in g["counts"].items():
            row = dict(group=key, n=g["n"], identities=g["identities"], column=arm, **count)
            for metric, info in g["metrics"].items():
                row[metric + "_mean"] = info[arm]["mean"]
            rows.append(row)
        for metric, p in g["metrics"].items():
            delta = p["E0_minus_Dplus"]
            lo, hi = delta["ci95"] or [None, None]
            paired.append(
                dict(
                    group=key,
                    metric=metric,
                    pairs=p["pairs"],
                    both=p.get("both"),
                    only_Dplus=p.get("only_Dplus"),
                    only_E0=p.get("only_E0"),
                    E0_minus_Dplus=delta["mean"],
                    lower=lo,
                    upper=hi,
                    draws=delta["valid_draws"],
                )
            )
    csv_table(folder / "summary.csv", rows)
    csv_table(folder / "paired.csv", paired)


def load(name):
    root, out = files.folders(name)
    _, items, refs = files.verified(name)
    folder = root / "evaluation"
    manifest = read(folder / "measured.json")
    check(root / "frozen.json", manifest["frozen"])
    check(score.__file__, manifest["code"])
    check(folder / "predictions.npz", manifest["predictions"])
    with np.load(folder / "predictions.npz", allow_pickle=False) as z:
        data = dict(z)
    rows = score.views(items, refs, out)
    hashes = [[f.get("sha256", "") for f in r["candidates"]] for r in rows]
    for x, y in (
        (data["columns"], ARMS),
        (data["index"], [t["index"] for t in items]),
        (data["png_sha256"], hashes),
        (data["valid"], np.asarray(hashes) != ""),
        (data["labels"], [rec.label for _, rec in refs]),
        (data["models"][0], "scratch"),
        (data["threshold"], 0.3777791306581295),
    ):
        np.testing.assert_array_equal(x, y)
    return folder, manifest, data, items, refs


def report(name):
    folder, manifest, data, items, refs = load(name)
    ev = events(data)
    random = np.isin(data["index"], a.RANDOM)
    if random.sum() != 32 or (~random).sum() != 20:
        raise ValueError("Wrong denominator")
    groups = {"random32": group(data, ev, random), "diagnostic20": group(data, ev, ~random)}
    record = dict(
        frozen=manifest["frozen"],
        n=len(items),
        models=data["models"].tolist(),
        threshold=float(data["threshold"]),
        audit=manifest["audit"],
        groups=groups,
        design_weight_sensitivity_random=group(data, ev, random, weighted=True),
    )
    write(folder / "results.json", record)
    csv_table(folder / "per_image.csv", detail(data, ev, items, refs))
    csv_table(folder / "ledger.csv", ledger(items, refs))
    tables(folder, groups)
    write(
        folder / "completion.json",
        dict(frozen=manifest["frozen"], code=digest(__file__), sha256=files.fingerprints(folder)),
    )
    for k, g in groups.items():
        print(k, g["n"], g["identities"], g["counts"])
    print("report", digest(folder / "completion.json"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=c.name)
    report(cli.parse_args().run)
