from __future__ import annotations

import numpy as np


def l2_normalize(embeddings: np.ndarray) -> np.ndarray:
    values = np.asarray(embeddings, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"Expected [N, D] embeddings; got {values.shape}")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("Zero-length identity embedding encountered")
    return values / norms


def paired_cosine(original: np.ndarray, anonymized: np.ndarray) -> np.ndarray:
    left, right = l2_normalize(original), l2_normalize(anonymized)
    if left.shape != right.shape:
        raise ValueError(f"Paired embeddings must match; got {left.shape} and {right.shape}")
    return np.sum(left * right, axis=1)


def closed_set_hits(
    probes: np.ndarray,
    probe_labels: np.ndarray,
    gallery: np.ndarray,
    gallery_labels: np.ndarray,
    topk: tuple[int, ...] = (1, 5),
) -> dict[str, np.ndarray]:
    """Retain one hit per probe so paired uncertainty uses the same gallery rankings."""
    probe_features = l2_normalize(probes)
    gallery_features = l2_normalize(gallery)
    labels = np.asarray(probe_labels)
    gallery_ids = np.asarray(gallery_labels)
    if len(probe_features) != len(labels) or len(gallery_features) != len(gallery_ids):
        raise ValueError("Feature and label counts must agree")
    similarities = probe_features @ gallery_features.T
    max_k = min(max(topk), len(gallery_features))
    order = np.argpartition(-similarities, kth=max_k - 1, axis=1)[:, :max_k]
    order_scores = np.take_along_axis(similarities, order, axis=1)
    order = np.take_along_axis(order, np.argsort(-order_scores, axis=1), axis=1)
    predicted_labels = gallery_ids[order]
    return {
        f"top{k}": np.any(predicted_labels[:, : min(k, max_k)] == labels[:, None], axis=1)
        for k in topk
    }


def closed_set_topk(
    probes: np.ndarray,
    probe_labels: np.ndarray,
    gallery: np.ndarray,
    gallery_labels: np.ndarray,
    topk: tuple[int, ...] = (1, 5),
) -> dict[str, float]:
    hits = closed_set_hits(probes, probe_labels, gallery, gallery_labels, topk)
    return {name: float(values.mean()) for name, values in hits.items()}


def calibrate_far_threshold(negative_scores: np.ndarray, far_target: float = 0.01) -> float:
    scores = np.asarray(negative_scores, dtype=np.float64).ravel()
    if not 0 < far_target < 1:
        raise ValueError("FAR target must be between zero and one")
    if len(scores) == 0:
        raise ValueError("At least one negative score is required")
    # Accept when score >= threshold; the upper FAR tail defines the fixed threshold.
    return float(np.quantile(scores, 1.0 - far_target, method="higher"))


def verification_at_threshold(
    positive_scores: np.ndarray,
    negative_scores: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    positives = np.asarray(positive_scores, dtype=np.float64).ravel()
    negatives = np.asarray(negative_scores, dtype=np.float64).ravel()
    if len(positives) == 0 or len(negatives) == 0:
        raise ValueError("Positive and negative score sets must both be non-empty")
    return {
        "threshold": float(threshold),
        "tar": float(np.mean(positives >= threshold)),
        "far": float(np.mean(negatives >= threshold)),
    }
