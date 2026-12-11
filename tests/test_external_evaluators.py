import numpy as np
import pytest

from facial_recog.core.config import _validate_external_eval, load_yaml
from facial_recog.evaluation.external_metrics import agreement, channels, cluster_interval, paired
from facial_recog.evaluation.external_models import CLASSES, canonical


def test_semantic_order_and_probability_contract():
    p = np.eye(7)
    names = ["Neutral", "Happy", "Sad", "Surprise", "Fear", "Disgust", "Anger"]
    np.testing.assert_array_equal(canonical(p, names, 7).argmax(1), [4, 3, 5, 6, 2, 1, 0])
    for bad in (p * 0.5, p - 0.1, p[:, :6], p * np.nan):
        with pytest.raises(ValueError):
            canonical(bad, CLASSES, 7)
    with pytest.raises(ValueError):
        canonical(p, ["Happy"] * 7, 7)


def test_degenerate_agreement_and_empty_confidence():
    p = np.full((4, 7), 1 / 7)
    assert agreement(p, p) == {"top1": 1, "kappa": None, "js": 0}
    r = paired(p, p, np.arange(4), {".70": np.zeros(4, bool)})
    assert r["macro_ecr"] == 1
    assert r["common_confident"][".70"]["ecr"] is None
    assert r["high_confidence"]["0.70"]["ecr"] is None
    assert r["ecr_ci95"] == [1, 1]


def test_continuous_disagreement_and_cluster_bootstrap():
    p = np.array([[0.0], [1.0]])
    result = channels(p, 1 - p, ["AU01"], au=True)
    assert result["channels"]["AU01"]["agreement_at_0.5"] == 0
    assert result["mae"] == result["rmse"] == 1
    assert channels(p, 1 - p, ["V"])["channels"]["V"]["ccc"] == -1
    assert channels(p * 0, p * 0, ["V"])["channels"]["V"]["pearson"] is None
    assert cluster_interval(np.array([0.0, 0.0, 1.0]), np.array([0, 0, 1])) == [0, 1]


def test_strict_model_and_protocol_schema():
    cfg = load_yaml("configs/eval/external_val.yaml")
    cfg["evaluators"]["emotieff"]["softmax"] = True
    with pytest.raises(ValueError):
        _validate_external_eval(cfg)
    del cfg["evaluators"]["emotieff"]["softmax"]
    cfg["evaluators"]["pyfeat"]["sha256"] = "unknown"
    with pytest.raises(ValueError):
        _validate_external_eval(cfg)
