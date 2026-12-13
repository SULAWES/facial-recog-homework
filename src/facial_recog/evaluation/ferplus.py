"""FER+ voter distributions and a separate, original-label FER-2013 comparison."""

from __future__ import annotations

import numpy as np

from facial_recog.datasets.ferplus import CLASSES
from facial_recog.evaluation.classification import classification_report
from facial_recog.evaluation.joint import _spearman


def probabilities(values: np.ndarray, width: int) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    if (
        x.ndim != 2 or x.shape[1] != width or not len(x) or not np.isfinite(x).all()
        or x.min() < 0 or x.max() > 1 or not np.allclose(x.sum(1), 1, rtol=0, atol=2e-6)
    ):
        raise ValueError(f"Invalid {width}-class probability matrix")
    return x


def seven_way(prediction: np.ndarray) -> np.ndarray:
    kept = probabilities(prediction, 9)[:, :7]
    mass = kept.sum(1, keepdims=True)
    if np.any(mass <= 0):
        raise ValueError("Cannot condition on zero seven-class probability")
    return kept / mass


def hard_report(truth: np.ndarray, prediction: np.ndarray) -> dict:
    """Rows are original FER-2013 labels. Columns are predicted classes."""
    p = probabilities(prediction, 7)
    if (
        truth.shape != (len(p),) or truth.dtype.kind not in "iu"
        or truth.min() < 0 or truth.max() >= 7
    ):
        raise ValueError("Expected paired FER-2013 integer labels")
    scores = classification_report(truth, p.argmax(1), 7)
    matrix = np.array(scores["confusion_matrix"])
    denominator = matrix.sum(0) + matrix.sum(1)
    f1 = np.divide(2 * matrix.diagonal(), denominator, out=np.zeros(7), where=denominator > 0)
    recall = [float(r) if np.isfinite(r) else None for r in scores["per_class_accuracy"]]
    return {
        "accuracy": scores["accuracy"], "macro_f1": float(f1.mean()),
        "recall": dict(zip(CLASSES[:7], recall, strict=True)),
        "support": scores["support"], "confusion_matrix": scores["confusion_matrix"],
    }


def correlation(x: np.ndarray, y: np.ndarray) -> dict:
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return {"pearson": None, "spearman": None}
    return {"pearson": float(np.corrcoef(x, y)[0, 1]), "spearman": _spearman(x, y)}


def calibration(target: np.ndarray, p: np.ndarray) -> list[dict]:
    """Decile-width bins above 0.1, with finer resolution below it for rare expressions."""
    edges = np.array([0, .005, .01, .02, .03, .05, .075, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1])
    index = np.searchsorted(edges[1:-1], p, side="right")
    curve = []
    for i in range(len(edges) - 1):
        mask = index == i
        curve.append({
            "lower": float(edges[i]), "upper": float(edges[i + 1]), "n": int(mask.sum()),
            "predicted": float(p[mask].mean()) if mask.any() else None,
            "observed": float(target[mask].mean()) if mask.any() else None,
        })
    return curve


def entropy(x: np.ndarray) -> np.ndarray:
    # Equal vote histograms must tie in rank even when the class order differs.
    x = np.sort(x, axis=1)
    return -(x * np.log(np.where(x > 0, x, 1.0))).sum(1)


def scores(target: np.ndarray, prediction: np.ndarray) -> tuple[dict, dict[str, np.ndarray]]:
    y = probabilities(target, 9)
    p = probabilities(prediction, 9)
    if p.shape != y.shape or np.any((p == 0) & (y > 0)):
        raise ValueError("Unpaired distributions or zero probability for positive mass")
    true_entropy, predicted_entropy = entropy(y), entropy(p)
    js = entropy(0.5 * (y + p)) - 0.5 * (true_entropy + predicted_entropy)
    errors = (p - y) ** 2
    per_image = {
        "soft_ce": -(y * np.log(np.where(p > 0, p, 1.0))).sum(1),
        "js": np.maximum(js, 0.0), "mse": errors.mean(1),
    }
    report = {key: float(values.mean()) for key, values in per_image.items()}
    report["entropy"] = {
        "predicted": float(predicted_entropy.mean()), "target": float(true_entropy.mean()),
        **correlation(true_entropy, predicted_entropy),
    }
    report["per_class"] = {}
    for i, name in enumerate(CLASSES):
        actual, predicted = y[:, i], p[:, i]
        curve = calibration(actual, predicted)
        report["per_class"][name] = {
            "mse": float(errors[:, i].mean()), "target_mean": float(actual.mean()),
            "predicted_mean": float(predicted.mean()), **correlation(actual, predicted),
            "calibration": curve,
            "ece": sum(b["n"] * abs(b["predicted"] - b["observed"]) for b in curve if b["n"])
            / len(p),
        }
        per_image[f"mse_{name}"] = errors[:, i]
    return report, per_image


def paired_gains(
    model: dict[str, np.ndarray], baseline: dict[str, np.ndarray], groups: np.ndarray,
    *, draws: int = 5000,
) -> dict:
    """Bootstrap paired error reductions by pixel group, keeping repeated panels together."""
    delta = np.column_stack([baseline[k] - model[k] for k in model])
    if groups.shape != (len(delta),) or not len(delta) or draws <= 0:
        raise ValueError("Expected paired pixel group IDs and positive bootstrap count")
    _, indices, counts = np.unique(groups, return_inverse=True, return_counts=True)
    sums = np.zeros((len(counts), delta.shape[1]))
    np.add.at(sums, indices, delta)
    rng = np.random.default_rng(42)
    samples = []
    for start in range(0, draws, 64):
        ids = rng.integers(len(counts), size=(min(64, draws - start), len(counts)))
        samples.append(sums[ids].sum(1) / counts[ids].sum(1, keepdims=True))
    intervals = np.quantile(np.vstack(samples), [0.025, 0.975], axis=0)
    return {
        key: {"reduction": float(delta[:, i].mean()), "ci95": intervals[:, i].tolist()}
        for i, key in enumerate(model)
    }


def ambiguity(y: np.ndarray, p: np.ndarray, votes: np.ndarray, average: np.ndarray) -> dict:
    peak = y.max(1)
    result = {"consensus": {}, "rare": {}}
    for name, mask in {
        "below_50pct": peak < .5,
        "50_to_below_80pct": (peak >= .5) & (peak < .8),
        "at_least_80pct": peak >= .8,
    }.items():
        if mask.any():
            result["consensus"][name] = {
                "n": int(mask.sum()), "target_entropy": float(entropy(y[mask]).mean()),
                "predicted_entropy": float(entropy(p[mask]).mean()),
                "predicted_peak": float(p[mask].max(1).mean()),
            }
    for i in (7, 8):
        v, actual, pred = votes[:, i], y[:, i], p[:, i]
        by_votes = {}
        for label, mask in (("0", v == 0), ("1", v == 1), ("2+", v >= 2)):
            if mask.any():
                by_votes[label] = {
                    "n": int(mask.sum()), "target": float(actual[mask].mean()),
                    "prediction": float(pred[mask].mean()),
                    "mse": float(((actual[mask] - pred[mask]) ** 2).mean()),
                    "baseline_mse": float(((actual[mask] - average[i]) ** 2).mean()),
                }
        high = pred >= np.quantile(pred, .9)
        result["rare"][CLASSES[i]] = {
            "by_votes": by_votes, "top1": int((p.argmax(1) == i).sum()),
            "upper_decile_n": int(high.sum()), "upper_decile_target": float(actual[high].mean()),
            "upper_decile_prediction": float(pred[high].mean()),
        }
    return result
