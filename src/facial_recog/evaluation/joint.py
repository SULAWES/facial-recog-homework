from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np


def pareto_frontier_flags(
    rows: list[dict[str, Any]],
    *,
    privacy_key: str = "identity_top1",
    utility_key: str = "ecr",
) -> list[bool]:
    """Mark non-dominated rows while minimizing identity accuracy and maximizing utility."""
    flags: list[bool] = []
    for index, row in enumerate(rows):
        privacy = float(row[privacy_key])
        utility = float(row[utility_key])
        dominated = False
        for other_index, other in enumerate(rows):
            if index == other_index:
                continue
            other_privacy = float(other[privacy_key])
            other_utility = float(other[utility_key])
            no_worse = other_privacy <= privacy and other_utility >= utility
            strictly_better = other_privacy < privacy or other_utility > utility
            if no_worse and strictly_better:
                dominated = True
                break
        flags.append(not dominated)
    return flags


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1)
        start = end
    return ranks


def _spearman(left: np.ndarray, right: np.ndarray) -> float:
    left_ranks = _average_ranks(np.asarray(left, dtype=np.float64))
    right_ranks = _average_ranks(np.asarray(right, dtype=np.float64))
    if float(left_ranks.std()) == 0.0 or float(right_ranks.std()) == 0.0:
        return float("nan")
    return float(np.corrcoef(left_ranks, right_ranks)[0, 1])


def monotonic_decrease_summary(
    strengths: np.ndarray,
    scores: np.ndarray,
    *,
    tolerance: float = 1e-6,
) -> dict[str, Any]:
    """Summarize whether per-sample linkability decreases as strength increases."""
    strengths = np.asarray(strengths, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    if strengths.ndim != 1 or scores.ndim != 2 or scores.shape[0] != len(strengths):
        raise ValueError("strengths must be R and scores must be RxN")
    if len(strengths) < 2 or scores.shape[1] == 0:
        raise ValueError("monotonic analysis needs at least two runs and one sample")
    order = np.argsort(strengths)
    ordered_strengths = strengths[order]
    if len(np.unique(ordered_strengths)) != len(ordered_strengths):
        raise ValueError("monotonic analysis strengths must be unique")
    ordered_scores = scores[order]
    violations = np.diff(ordered_scores, axis=0) > tolerance
    per_sample_monotonic = ~violations.any(axis=0)
    correlations = np.asarray(
        [_spearman(ordered_strengths, ordered_scores[:, index]) for index in range(scores.shape[1])]
    )
    valid_correlations = correlations[np.isfinite(correlations)]
    aggregate_means = ordered_scores.mean(axis=1)
    return {
        "strengths": ordered_strengths.tolist(),
        "runs": int(len(ordered_strengths)),
        "samples": int(scores.shape[1]),
        "expected_direction": "decreasing",
        "sample_monotonic_rate": float(per_sample_monotonic.mean()),
        "sample_violation_rate": float(1.0 - per_sample_monotonic.mean()),
        "transition_violation_rate": float(violations.mean()),
        "mean_sample_spearman": (
            float(valid_correlations.mean()) if len(valid_correlations) else float("nan")
        ),
        "median_sample_spearman": (
            float(np.median(valid_correlations)) if len(valid_correlations) else float("nan")
        ),
        "constant_samples": int(len(correlations) - len(valid_correlations)),
        "aggregate_mean_spearman": _spearman(ordered_strengths, aggregate_means),
    }


def write_joint_table(path: str | Path, rows: list[dict[str, Any]]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "run",
        "method",
        "strength",
        "samples",
        "identity_top1",
        "identity_top5",
        "paired_cosine_mean",
        "paired_tar_at_val_far",
        "ecr",
        "macro_ecr",
        "mean_js_divergence",
        "active_expression_classes",
        "expression_entropy",
        "mean_latency_ms",
        "pareto",
    )
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row[field] for field in fields} for row in rows)


def plot_privacy_utility(path: str | Path, rows: list[dict[str, Any]]) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("Install the project with the 'eval' extra to create the plot") from exc

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 5.5))
    methods = sorted({str(row["method"]) for row in rows if row["method"] != "original"})
    for method in methods:
        selected = [row for row in rows if row["method"] == method]
        selected.sort(key=lambda row: float(row["strength"]))
        axis.plot(
            [100.0 * float(row["identity_top1"]) for row in selected],
            [100.0 * float(row["ecr"]) for row in selected],
            marker="o",
            label=method,
        )
        for row in selected:
            axis.annotate(
                f"{float(row['strength']):g}",
                (100.0 * float(row["identity_top1"]), 100.0 * float(row["ecr"])),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=8,
            )
    original = next((row for row in rows if row["method"] == "original"), None)
    if original is not None:
        axis.scatter(
            [100.0 * float(original["identity_top1"])],
            [100.0 * float(original["ecr"])],
            marker="*",
            s=150,
            color="black",
            label="original",
            zorder=5,
        )
    frontier = [row for row in rows if row["method"] != "original" and row["pareto"]]
    if frontier:
        axis.scatter(
            [100.0 * float(row["identity_top1"]) for row in frontier],
            [100.0 * float(row["ecr"]) for row in frontier],
            s=90,
            facecolors="none",
            edgecolors="red",
            linewidths=1.5,
            label="Pareto frontier",
            zorder=4,
        )
    axis.set_xlabel("Anonymous identity Top-1 (%) — lower is better")
    axis.set_ylabel("Expression consistency ECR (%) — higher is better")
    axis.set_title("M2-Core-0 privacy–utility trade-off")
    axis.grid(True, alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(destination, dpi=180)
    plt.close(figure)
