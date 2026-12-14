import numpy as np
import pytest
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import roc_auc_score

from scripts.eval.m3_blind_js import cluster_auc, divergence, summarize, survey, typical


def test_natural_log_js_and_pairing():
    p = np.eye(7)[[0, 0, 0, 1]]
    np.testing.assert_allclose(divergence(p), [0, np.log(2)])
    a = np.random.default_rng(77).dirichlet(np.ones(9), 8)
    expected = jensenshannon(a[::2], a[1::2], axis=1) ** 2
    np.testing.assert_allclose(divergence(a), expected)
    with pytest.raises(ValueError):
        divergence(a[:-1])
    with pytest.raises(ValueError):
        divergence(2 * a)


def test_kept_is_positive_and_ties_count_half():
    y = np.array([True, True, False, False])
    ids = np.array([0, 1, 0, 1])
    x = np.array([0, 1, 1, 2]) / 4
    js = np.column_stack((x, x, 0.5 - x, np.zeros(4)))
    stats = summarize(y, js, ids)
    assert stats["models"]["plus9"]["auc"] == roc_auc_score(y, -x) == 0.875
    assert stats["models"]["scratch"]["auc"] == 0.125
    assert stats["models"]["pretrained"]["auc"] == 0.5
    assert stats["plus9_minus"]["plus7"]["ci"] == [0, 0]
    draws = cluster_auc(y, js, ids)
    assert set(draws[:, 0]) == {0.875, 1}
    np.testing.assert_allclose(draws[:, 0] + draws[:, 2], 1)
    assert len(typical(y, js)) == 4


def test_question_order_abstentions_and_duplicates():
    from facial_recog.datasets.ferplus import CLASSES

    rows, answers = [], []
    for side in (1, 0):
        for i in reversed(range(70)):
            scratch = i < 10 or 25 <= i < 40
            r34 = i < 8 or 25 <= i < 40
            rows.append(
                dict(pair=i, side=side, pred=[side * int(not scratch), side * int(not r34)])
            )
            answers.append(7 if i >= 68 and not side else side * int(i >= 25))
    key = dict(
        survey="ca899662c0ca089b2ca3",
        classes=CLASSES[:7],
        models=["scratch", "pretrained"],
        rows=rows,
    )
    response = dict(survey=key["survey"], answers=answers)
    idx, data = survey(key, response)
    assert idx.tolist() == list(range(68))
    assert data[0, :, 1].tolist() == [139, 69]
    rows[-1]["side"] = 1
    with pytest.raises(ValueError, match="Duplicate"):
        survey(key, response)
