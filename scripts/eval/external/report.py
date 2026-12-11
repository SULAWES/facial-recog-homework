"""Render diagnostics from frozen prediction shards, without invoking a recognition model."""

from __future__ import annotations

import csv
import json
import tempfile
from itertools import combinations
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from facial_recog.evaluation.external_metrics import (
    agreement,
    channels,
    cluster_interval,
    distribution,
    paired,
)
from facial_recog.evaluation.external_models import AUS, CLASSES, digest
from facial_recog.evaluation.joint import pareto_frontier_flags


def table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def confidence_masks(orig, names):
    probabilities = np.stack([orig[n + "_fer"].max(1) for n in names])
    return {f"{t:.2f}": (probabilities >= t).all(0) for t in (0.7, 0.8)}


def original_report(orig, names, output):
    result = {"distributions": {}, "pairs": {}}
    for n in names:
        result["distributions"][n] = distribution(orig[n + "_fer"])
        result["pairs"][n] = {m: agreement(orig[n + "_fer"], orig[m + "_fer"]) for m in names}
    result["common_confident_counts"] = {
        k: int(v.sum()) for k, v in confidence_masks(orig, names).items()
    }
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    for metric, ax in zip(("top1", "kappa", "js"), axes, strict=True):
        matrix = np.array(
            [[result["pairs"][n][m][metric] for m in names] for n in names], dtype=float
        )
        im = ax.imshow(matrix, cmap="Blues")
        fig.colorbar(im, ax=ax, shrink=0.65)
        ax.set(xticks=range(len(names)), yticks=range(len(names)), title=metric)
        ax.set_xticklabels(names, rotation=40, ha="right")
        ax.set_yticklabels(names)
        for (i, j), val in np.ndenumerate(matrix):
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                color="white" if im.norm(val) > 0.55 else "black",
            )
    fig.savefig(output / "agreement.png", dpi=150)
    plt.close(fig)
    rows = []
    for i, path in enumerate(orig["paths"]):
        pred = {n: int(orig[n + "_fer"][i].argmax()) for n in names}
        votes = int(np.bincount(list(pred.values()), minlength=7).max())
        rows.append(
            dict(
                path=str(path),
                identity=int(orig["labels"][i]),
                max_votes=votes,
                majority=votes > len(names) / 2,
                unanimous=votes == len(names),
                no_majority=votes <= len(names) / 2,
                **{n: CLASSES[v] for n, v in pred.items()},
                **{n + "_confidence": float(orig[n + "_fer"][i].max()) for n in names},
            )
        )
    table(output / "original_cases.csv", rows)
    result["vote_counts"] = {
        str(v): sum(r["max_votes"] == v for r in rows) for v in range(1, len(names) + 1)
    }
    return result


def plots(rows, names, out):
    fig, axes = plt.subplots(
        len(names), 1, figsize=(11, 3.6 * len(names)), squeeze=False, layout="constrained"
    )
    pfig, paxes = plt.subplots(
        2, (len(names) + 1) // 2, figsize=(14, 8), squeeze=False, layout="constrained"
    )
    for name, ax, pax in zip(names, axes.flat, paxes.flat, strict=False):
        data = [r for r in rows if r["evaluator"] == name]
        flags = pareto_frontier_flags(data)
        for r, flag in zip(data, flags, strict=True):
            r["pareto"] = flag
        for method in sorted({r["method"] for r in data}):
            subset = sorted((r for r in data if r["method"] == method), key=lambda r: r["strength"])
            pax.plot(
                [r["identity_top1"] for r in subset],
                [r["ecr"] for r in subset],
                marker="o",
                ms=4,
                linewidth=0.8,
                label=method,
            )
        frontier = sorted((r for r in data if r["pareto"]), key=lambda r: r["identity_top1"])
        pax.plot(
            [r["identity_top1"] for r in frontier],
            [r["ecr"] for r in frontier],
            "k--",
            lw=1,
            label="Pareto",
        )
        pax.set(title=name, xlabel="Frozen M1 identity Top-1", ylabel="ECR")
        x = np.arange(len(data))
        ax.bar(x - 0.2, [r["ecr"] for r in data], 0.4, label="ECR")
        ax.bar(x + 0.2, [r["macro_ecr"] for r in data], 0.4, label="Macro-ECR")
        ax.set(title=name, xticks=x, ylim=(0, 1))
        ax.set_xticklabels(
            [r["method"] + " " + str(r["strength"]) for r in data],
            rotation=65,
            ha="right",
            fontsize=7,
        )
        ax.legend()
    paxes.flat[0].legend(fontsize=7)
    fig.savefig(out / "utility.png", dpi=160)
    pfig.savefig(out / "pareto.png", dpi=160)
    plt.close("all")


def final_report(assets, cfg, root, lock):
    if (root / "summary").exists():
        raise FileExistsError("Summary already published")
    names = list(cfg["evaluators"])
    phase = json.loads((root / "phase_one.json").read_text())
    if phase["lock"] != lock:
        raise ValueError("Original validation does not match frozen assets")
    with np.load(root / "predictions/pins_val.npz") as f:
        orig = dict(f)
    if str(orig["lock"]) != lock:
        raise ValueError("Original prediction shard differs from frozen protocol")
    common = confidence_masks(orig, names)
    ids = orig["labels"]
    rows, cases, details, scores, contrasts = [], [], {}, {}, []
    for key, run in assets["runs"].items():
        path = root / "predictions" / (key + ".npz")
        with np.load(path) as f:
            if (
                not np.array_equal(f["paths"], orig["paths"])
                or not np.array_equal(f["labels"], ids)
                or not np.array_equal(f["boxes"], orig["boxes"])
                or str(f["lock"]) != lock
            ):
                raise ValueError(f"Unpaired shard {key}")
            details[key] = {"privacy": run["privacy"], "sha256": digest(path), "utility": {}}
            scores[key] = {}
            for n in names:
                p, q = orig[n + "_fer"], f[n + "_fer"]
                metrics = paired(p, q, ids, common)
                if n == "scratch" and (
                    abs(metrics["ecr"] - run["historical_ecr"]) > 1e-12
                    or abs(metrics["macro_ecr"] - run["historical_macro"]) > 1e-12
                ):
                    raise ValueError(f"Frozen scratch replay mismatch at {key}")
                scores[key][n] = (p.argmax(1) == q.argmax(1)).astype(float)
                details[key]["utility"][n] = metrics
                rows.append(
                    dict(
                        run=key,
                        method=run["method"],
                        strength=run["strength"],
                        evaluator=n,
                        identity_top1=run["privacy"]["closed_set"]["top1"],
                        tar=run["privacy"]["paired_tar_at_val_far"],
                        ecr=metrics["ecr"],
                        macro_ecr=metrics["macro_ecr"],
                        js=metrics["mean_js_divergence"],
                        low=metrics["ecr_ci95"][0],
                        high=metrics["ecr_ci95"][1],
                    )
                )
            if "pyfeat" in names:
                details[key]["au_probability"] = channels(
                    orig["pyfeat_au"], f["pyfeat_au"], AUS, au=True
                )
                details[key]["va"] = channels(
                    orig["pyfeat_va"], f["pyfeat_va"], ("valence", "arousal")
                )
            count = np.stack(list(scores[key].values())).sum(0)
            for label, mask in [
                ("all_changed", count == 0),
                ("all_preserved", count == len(names)),
                ("mixed", (count > 0) & (count < len(names))),
            ]:
                for i in np.flatnonzero(mask)[:3]:
                    cases.append(
                        dict(
                            run=key,
                            kind=label,
                            path=str(orig["paths"][i]),
                            identity=int(ids[i]),
                            **{
                                n: CLASSES[orig[n + "_fer"][i].argmax()]
                                + "->"
                                + CLASSES[f[n + "_fer"][i].argmax()]
                                for n in names
                            },
                        )
                    )
            for a, b in combinations(names, 2):
                delta = scores[key][b] - scores[key][a]
                contrasts.append(
                    dict(
                        a=a,
                        b=b,
                        scope=key,
                        difference=float(delta.mean()),
                        ci95=cluster_interval(delta, ids),
                    )
                )
    # Paired same-evaluator method/strength contrasts, including privacy-matched comparisons.
    for a, b in combinations(scores, 2):
        for n in names:
            delta = scores[b][n] - scores[a][n]
            contrasts.append(
                dict(
                    a=a,
                    b=b,
                    scope=n,
                    difference=float(delta.mean()),
                    ci95=cluster_interval(delta, ids),
                )
            )
    with tempfile.TemporaryDirectory(dir=root) as temp:
        folder = Path(temp) / "summary"
        folder.mkdir()
        plots(rows, names, folder)
        table(folder / "utility.csv", rows)
        table(folder / "cases.csv", cases)
        table(folder / "paired_differences.csv", contrasts)
        (folder / "results.json").write_text(
            json.dumps(dict(lock=lock, runs=details), allow_nan=False, indent=1)
        )
        folder.rename(root / "summary")
