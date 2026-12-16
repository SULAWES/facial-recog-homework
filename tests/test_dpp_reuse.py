from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.portrait_val.dpp import reuse


def test_column_order_and_full_index():
    a = dict(v=1, p=dict(Dplus=60, Scout=10))
    b = dict(v=0, p=dict(Dplus=0, Scout=1))
    meta = dict(rows={"0": a, "1": b}, names=["Original", "Dplus", "Scout"])
    result = reuse.assignments(meta, 2)
    assert result["Dplus"].tolist() == [0, 60]
    assert result["Scout"].tolist() == [1, 10]
    b["v"] = 1
    with pytest.raises(ValueError, match="order"):
        reuse.assignments(meta, 2)
    b["v"] = 0
    b["p"]["Scout"] = 64
    with pytest.raises(ValueError, match="proxy"):
        reuse.assignments(meta, 2)


def test_identity_resampling_does_not_create_artificial_pairs():
    ids = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2, 3])
    proxies = np.array([0, 1, 0, 1, 1, 0, 0, 0, 4, 1])
    boot = SimpleNamespace(n=4, draw=np.array([[0, 0, 0, 1], [1, 2, 2, 3], [3, 3, 3, 3]]))
    w = reuse.multiplicities(boot)
    np.testing.assert_array_equal(w, [[1, 1, 1, 1], [3, 1, 0, 0], [0, 1, 2, 1], [0, 0, 0, 4]])
    out = reuse.rates(ids, proxies, w)
    for j, weights in enumerate(w[:3]):
        total = {True: 0.0, False: 0.0}
        matches = dict(total)
        for a, b in combinations(range(len(ids)), 2):
            same = ids[a] == ids[b]
            weight = weights[ids[a]] if same else weights[ids[a]] * weights[ids[b]]
            matches[same] += weight * int(proxies[a] == proxies[b])
            total[same] += weight
        s, o = [matches[t] / total[t] for t in (True, False)]
        macro = np.average([1 / 3, 1, 1 / 2], weights=weights[:3])
        np.testing.assert_allclose(
            [out[k][j] for k in reuse.MEASURES], [s, o, s - o, macro], atol=1e-14,
        )
    assert all(np.isnan(r[3]) for r in out.values())
    with pytest.raises(ValueError, match="assignment"):
        reuse.rates(ids, proxies - 1, w)
    with pytest.raises(ValueError, match="assignment"):
        reuse.rates(ids[1:], proxies, w)


def test_conditional_repeat_is_expected_same_proxy_probability():
    idx = np.array([0, 0, 0, 1, 1])
    p = reuse.chances([[0], [0, 2], [1, 2, 3, 4], [2, 4], [2, 3]])
    w = np.array([[1, 1], [2, 3]], float)
    out = reuse.pair_rates(idx, p, w)
    for j, (a, b) in enumerate(w):
        own = (a * (1 / 2 + 0 + 1 / 8) + b * (1 / 4)) / (3 * a + b)
        across = (0 + 0 + 1 / 4 + 1 / 4 + 1 / 4 + 1 / 4) / 6
        assert out["same"][j] == pytest.approx(own)
        assert out["other"][j] == pytest.approx(across)
        assert out["gap"][j] == pytest.approx(own - across)
    flat = reuse.pair_rates(idx, np.full((len(idx), 64), 1 / 64), w)
    assert np.all(flat["same"] == 1 / 64)
    assert np.all(flat["gap"] == 0)
    for pool in ([], [1, 1], [-1], [64]):
        with pytest.raises(ValueError, match="proxy set"):
            reuse.chances([pool])
    with pytest.raises(ValueError, match="probabilities"):
        reuse.pair_rates(idx, p * 0.5, w)
