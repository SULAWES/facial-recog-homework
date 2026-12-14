import numpy as np
import pytest

from scripts.portrait_val.anon.census_check import goals, union


def test_seven_goals_keep_strict_boundaries_and_exclude_only_undefined_draws():
    metrics = dict(
        top1=np.array([0.09, 0.10, 0.09, 0.09]),
        tar=np.array([0.17, 0.18, 0.17, 0.17]),
        scratch=np.full(4, 0.60),
        scratch_macro=np.array([0.4, 0.4, np.nan, 0.4]),
        nonneutral=np.full(4, 0.60),
        mean_ecr=np.full(4, 0.62),
        detected=np.full(4, 0.99),
    )
    assert goals(metrics) == dict(point=7, valid=2, histogram=[0, 0, 0, 0, 0, 1, 0, 1])
    metrics["scratch_macro"][0] = np.nan
    with pytest.raises(ValueError, match="unavailable"):
        goals(metrics)


def test_union_preserves_failed_detection_removes_weights_and_checks_duplicates():
    a = dict(paths=["a", "b"], weights=[9.0, 1.0], threshold=0.3)
    b = dict(paths=["c", "d"], weights=[1.0, 1.0], threshold=0.3)
    detections = [
        dict(indices=[0], cosine=[0.35], detected=1),
        dict(indices=[0, 1], cosine=[0.25, 0.45], detected=2),
    ]
    d, det = union(a, b, detections)
    np.testing.assert_array_equal(d["weights"], np.ones(4))
    assert det == dict(attempted=4, indices=[0, 2, 3], cosine=[0.35, 0.25, 0.45], detected=3)
    with pytest.raises(ValueError, match="Duplicate"):
        union(a, a, detections)
    with pytest.raises(AssertionError):
        union(a, dict(b, threshold=0.2), detections)
