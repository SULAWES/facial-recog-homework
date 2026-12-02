from __future__ import annotations

import numpy as np


def classification_report(
    labels: np.ndarray,
    predictions: np.ndarray,
    num_classes: int,
) -> dict[str, object]:
    truth = np.asarray(labels, dtype=np.int64).ravel()
    predicted = np.asarray(predictions, dtype=np.int64).ravel()
    if truth.shape != predicted.shape or len(truth) == 0:
        raise ValueError("Labels and predictions must be non-empty and have matching shapes")
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(matrix, (truth, predicted), 1)
    support = matrix.sum(axis=1)
    correct = np.diag(matrix)
    per_class = np.divide(
        correct,
        support,
        out=np.full(num_classes, np.nan, dtype=np.float64),
        where=support > 0,
    )
    return {
        "accuracy": float(np.mean(truth == predicted)),
        "macro_accuracy": float(np.nanmean(per_class)),
        "per_class_accuracy": per_class.tolist(),
        "support": support.tolist(),
        "confusion_matrix": matrix.tolist(),
    }


def verification_scores(
    embeddings: np.ndarray,
    labels: np.ndarray,
    *,
    max_negative_pairs: int = 50000,
    seed: int = 20261202,
) -> tuple[np.ndarray, np.ndarray]:
    features = np.asarray(embeddings, dtype=np.float64)
    identities = np.asarray(labels, dtype=np.int64)
    features /= np.linalg.norm(features, axis=1, keepdims=True).clip(min=1e-12)
    positive_parts: list[np.ndarray] = []
    for identity in np.unique(identities):
        selected = features[identities == identity]
        if len(selected) < 2:
            continue
        rows, columns = np.triu_indices(len(selected), k=1)
        positive_parts.append(np.sum(selected[rows] * selected[columns], axis=1))
    if not positive_parts:
        raise ValueError("No positive verification pairs could be formed")
    positive_scores = np.concatenate(positive_parts)

    rng = np.random.default_rng(seed)
    negative_parts: list[np.ndarray] = []
    remaining = max_negative_pairs
    while remaining > 0:
        batch_size = min(max(remaining * 2, 1024), 200000)
        left = rng.integers(0, len(features), size=batch_size)
        right = rng.integers(0, len(features), size=batch_size)
        valid = identities[left] != identities[right]
        if not np.any(valid):
            continue
        left, right = left[valid][:remaining], right[valid][:remaining]
        negative_parts.append(np.sum(features[left] * features[right], axis=1))
        remaining -= len(left)
    return positive_scores, np.concatenate(negative_parts)
