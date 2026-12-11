"""Paired diagnostics. Scores refer to predictions, never to true Pins expressions."""

from __future__ import annotations

import numpy as np

from facial_recog.evaluation.utility import expression_consistency, mean_js_divergence


def agreement(p, q):
    a, b = p.argmax(1), q.argmax(1)
    observed = float(np.mean(a == b))
    expected = (np.bincount(a, minlength=7) @ np.bincount(b, minlength=7)) / len(a) ** 2
    return dict(
        top1=observed,
        kappa=float((observed - expected) / (1 - expected)) if expected < 1 else None,
        js=mean_js_divergence(p, q),
    )


def distribution(p):
    counts = np.bincount(p.argmax(1), minlength=7)
    share = counts / len(p)
    nonzero = share[share > 0]
    confidence = p.max(1)
    return dict(
        counts=counts.tolist(),
        share=share.tolist(),
        classes_present=int(len(nonzero)),
        classes_above_1pct=int(sum(share >= 0.01)),
        label_entropy_nats=float(-nonzero @ np.log(nonzero)),
        mean_posterior_entropy_nats=float(-np.mean((p * np.log(p.clip(1e-30))).sum(1))),
        confidence_quantiles=np.quantile(confidence, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]).tolist(),
        confidence_histogram_deciles=np.histogram(confidence, np.linspace(0, 1, 11))[0].tolist(),
    )


def cluster_interval(values, identities, mask=None):
    """Percentile CI, resample identities with replacement, image-weighted mean within draw."""
    if mask is not None:
        values, identities = values[mask], identities[mask]
    if not len(values):
        return None
    _, group = np.unique(identities, return_inverse=True)
    counts = np.bincount(group)
    sums = np.bincount(group, weights=values)
    draws = np.random.default_rng(42).integers(len(counts), size=(5000, len(counts)))
    return np.quantile(sums[draws].sum(1) / counts[draws].sum(1), [0.025, 0.975]).tolist()


def paired(p, q, identities, common):
    result = expression_consistency(p, q)
    for v in result["high_confidence"].values():
        if not v["count"]:
            v["ecr"] = None
    same = (p.argmax(1) == q.argmax(1)).astype(float)
    result["ecr_ci95"] = cluster_interval(same, identities)
    result["common_confident"] = {}
    for threshold, mask in common.items():
        result["common_confident"][threshold] = dict(
            count=int(mask.sum()),
            coverage=float(mask.mean()),
            ecr=float(same[mask].mean()) if mask.any() else None,
            mean_js=mean_js_divergence(p[mask], q[mask]) if mask.any() else None,
            ecr_ci95=cluster_interval(same, identities, mask),
        )
    return result


def channels(a, b, names, *, au=False):
    if a.shape != b.shape or a.shape != (len(a), len(names)) or len(a) == 0:
        raise ValueError("Unpaired continuous predictions")
    a, b = a.astype(float), b.astype(float)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Non-finite continuous values")
    error = b - a
    per_channel = {}
    for i, name in enumerate(names):
        x, y, delta = a[:, i], b[:, i], error[:, i]
        cov = ((x - x.mean()) * (y - y.mean())).mean()
        denom = x.var() + y.var() + (x.mean() - y.mean()) ** 2
        row = dict(
            mae=float(np.abs(delta).mean()),
            rmse=float(np.sqrt(np.mean(delta**2))),
            mean_change=float(delta.mean()),
            pearson=float(cov / (x.std() * y.std())) if x.std() and y.std() else None,
        )
        if au:
            row["agreement_at_0.5"] = float(np.mean((x >= 0.5) == (y >= 0.5)))
        else:
            row["ccc"] = float(2 * cov / denom) if denom else None
        per_channel[name] = row
    return dict(
        mae=float(np.abs(error).mean()),
        rmse=float(np.sqrt(np.mean(error**2))),
        channels=per_channel,
    )
