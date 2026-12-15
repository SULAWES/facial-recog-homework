import numpy as np
import pytest

from scripts.portrait_val.dpp.bank import shortlist


def test_shortlist_unique_diverse_independent_of_slot_order_on_distinct_risks():
    gen = np.random.default_rng(9)
    n = 64
    features = gen.normal(size=(n, 3, 512))
    features /= np.linalg.norm(features, axis=2, keepdims=True)
    data = dict(identity=features, canonical=gen.normal(size=(n, 63)))
    query = features[10]
    chosen, risk = shortlist(data, query, 8)
    assert len(chosen) == len(set(chosen)) == 8
    assert chosen[0] == risk.argmin()
    assert 10 not in chosen and risk[chosen].mean() < 0
    order = gen.permutation(n)
    other, _ = shortlist({k: v[order] for k, v in data.items()}, query, 8)
    assert chosen == order[other].tolist()
    with pytest.raises(ValueError):
        shortlist(data, query, 65)
    with pytest.raises(ValueError):
        shortlist(data, query[:2], 4)
