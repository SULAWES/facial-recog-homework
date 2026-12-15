import numpy as np
import pytest

from scripts.portrait_val.dpp import forecast, priors


def data_for_test():
    rng = np.random.default_rng(6)
    references = dict(
        identity=rng.normal(size=(64, 2, 12)), canonical=rng.normal(size=(64, 63))
    )
    src = rng.normal(size=(256, 12))
    query = rng.normal(size=(256, 2, 12))
    aff = priors.affinities(query, references["identity"])
    proxy = rng.integers(0, 64, len(src))
    y = rng.normal(size=(len(src), 3))
    return src, aff, proxy, y, references


def test_train_only_preselection_and_single_source_replay():
    src, aff, proxy, y, refs = data_for_test()
    p, pred = forecast.fit(src, aff, proxy, y, refs, 16)
    for i in range(16):
        values = forecast.predict(p, src[i], aff[i])
        np.testing.assert_allclose(values[proxy[i]], pred[i], atol=1e-9)
    # Even the learned normalizers and rotations must ignore the first 16 rows.
    src[:16] += 100
    y[:16] *= 4
    aff[:16] -= 3
    other, _ = forecast.fit(src, aff, proxy, y, refs, 16)
    for k in p:
        np.testing.assert_array_equal(p[k], other[k])
    with pytest.raises(ValueError):
        forecast.predict(p, src[0], aff[0, :63])


def test_screen_requires_incremental_validation_evidence():
    rng = np.random.default_rng(419)
    truth = rng.normal(size=(128, 3))
    noise = rng.normal(size=truth.shape)
    raw = truth + noise
    paired = truth + noise * [0.2, 1.0, 1.2]
    gains = forecast.compare(truth, noise, raw, paired)
    assert gains["privacy"]["eligible"]
    assert not gains["expression"]["eligible"]
    assert not gains["gap"]["eligible"]
    assert gains["privacy"]["relative_mse_reduction"] == pytest.approx(0.96)
