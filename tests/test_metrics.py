import numpy as np
import pytest

from facial_recog.evaluation.joint import monotonic_decrease_summary
from facial_recog.evaluation.privacy import (
    calibrate_far_threshold,
    closed_set_topk,
    paired_cosine,
    verification_at_threshold,
)
from facial_recog.evaluation.utility import expression_consistency


def test_privacy_metrics() -> None:
    gallery = np.eye(3)
    labels = np.arange(3)
    assert closed_set_topk(gallery, labels, gallery, labels, (1,))["top1"] == 1.0
    np.testing.assert_allclose(paired_cosine(gallery, gallery), 1.0)
    negatives = np.linspace(-1, 0.5, 101)
    threshold = calibrate_far_threshold(negatives, 0.01)
    result = verification_at_threshold(np.array([0.8, 0.9]), negatives, threshold)
    assert result["tar"] == 1.0
    assert result["far"] <= 0.02


def test_expression_consistency_includes_collapse_diagnostics() -> None:
    original = np.eye(3)[[0, 1, 2, 0]]
    anonymized = np.eye(3)[[0, 1, 0, 0]]
    result = expression_consistency(original, anonymized, confidence_thresholds=(0.8,))
    assert result["ecr"] == 0.75
    assert result["original"]["nonzero_classes"] == 3
    assert result["anonymized"]["nonzero_classes"] == 2
    assert result["high_confidence"]["0.80"]["coverage"] == 1.0
    assert len(result["transition_matrix"]) == 3


def test_monotonic_decrease_summary_reports_sample_violations() -> None:
    strengths = np.asarray([0.0, 0.5, 1.0])
    scores = np.asarray(
        [
            [0.9, 0.8, 0.5],
            [0.6, 0.9, 0.5],
            [0.2, 0.4, 0.5],
        ]
    )
    result = monotonic_decrease_summary(strengths, scores)
    assert result["sample_monotonic_rate"] == 2 / 3
    assert result["sample_violation_rate"] == pytest.approx(1 / 3)
    assert result["constant_samples"] == 1
    assert result["aggregate_mean_spearman"] == -1.0
