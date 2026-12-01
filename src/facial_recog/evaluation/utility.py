from __future__ import annotations

import numpy as np


def _probabilities(values: np.ndarray) -> np.ndarray:
    probabilities = np.asarray(values, dtype=np.float64)
    if probabilities.ndim != 2 or probabilities.shape[1] < 2:
        raise ValueError(f"Expected probabilities with shape [N, C]; got {probabilities.shape}")
    if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0):
        raise ValueError("Probabilities must be finite and non-negative")
    row_sums = probabilities.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0):
        raise ValueError("Every probability row must have a positive sum")
    return probabilities / row_sums


def _distribution_stats(
    labels: np.ndarray, classes: int, active_threshold: float
) -> dict[str, object]:
    counts = np.bincount(labels, minlength=classes)
    distribution = counts / max(counts.sum(), 1)
    nonzero = distribution > 0
    entropy = -float(np.sum(distribution[nonzero] * np.log(distribution[nonzero])))
    return {
        "distribution": distribution.tolist(),
        "active_classes_at_threshold": int(np.count_nonzero(distribution >= active_threshold)),
        "nonzero_classes": int(np.count_nonzero(nonzero)),
        "entropy": entropy,
    }


def mean_js_divergence(original: np.ndarray, anonymized: np.ndarray) -> float:
    left, right = _probabilities(original), _probabilities(anonymized)
    if left.shape != right.shape:
        raise ValueError(f"Paired probabilities must match; got {left.shape} and {right.shape}")
    midpoint = 0.5 * (left + right)

    def kl_divergence(first: np.ndarray, second: np.ndarray) -> np.ndarray:
        terms = np.zeros_like(first)
        mask = first > 0
        terms[mask] = first[mask] * np.log(first[mask] / second[mask])
        return terms.sum(axis=1)

    divergences = 0.5 * kl_divergence(left, midpoint) + 0.5 * kl_divergence(right, midpoint)
    return float(np.mean(divergences))


def expression_consistency(
    original: np.ndarray,
    anonymized: np.ndarray,
    *,
    confidence_thresholds: tuple[float, ...] = (0.7, 0.8),
    active_threshold: float = 0.01,
) -> dict[str, object]:
    left, right = _probabilities(original), _probabilities(anonymized)
    if left.shape != right.shape:
        raise ValueError(f"Paired probabilities must match; got {left.shape} and {right.shape}")
    if len(left) == 0:
        raise ValueError("At least one paired prediction is required")
    classes = left.shape[1]
    original_labels = left.argmax(axis=1)
    anonymized_labels = right.argmax(axis=1)
    consistent = original_labels == anonymized_labels
    matrix = np.zeros((classes, classes), dtype=np.int64)
    np.add.at(matrix, (original_labels, anonymized_labels), 1)
    per_class = []
    for class_index in range(classes):
        selected = original_labels == class_index
        per_class.append(float(consistent[selected].mean()) if selected.any() else None)
    present_values = [value for value in per_class if value is not None]
    confidence = left.max(axis=1)
    high_confidence: dict[str, dict[str, float | int]] = {}
    for threshold in confidence_thresholds:
        selected = confidence >= threshold
        key = f"{threshold:.2f}"
        high_confidence[key] = {
            "coverage": float(selected.mean()),
            "count": int(selected.sum()),
            "ecr": float(consistent[selected].mean()) if selected.any() else float("nan"),
        }
    return {
        "count": len(left),
        "ecr": float(consistent.mean()),
        "macro_ecr": float(np.mean(present_values)),
        "per_original_predicted_class_ecr": per_class,
        "transition_matrix": matrix.tolist(),
        "original": _distribution_stats(original_labels, classes, active_threshold),
        "anonymized": _distribution_stats(anonymized_labels, classes, active_threshold),
        "high_confidence": high_confidence,
        "mean_js_divergence": mean_js_divergence(left, right),
    }
