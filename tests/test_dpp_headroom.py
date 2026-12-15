import numpy as np
import pytest

from scripts.portrait_val.dpp import headroom


def test_saturation_is_measured_on_the_open_directions_and_uses_strict_limit():
    y = np.arange(7)
    delta = np.zeros((7, 63))
    delta[2, 39] = -0.96
    delta[2, 53] = 0.95
    r = headroom.saturation(delta, y)
    assert r["fear"]["mean"] == 1 / 45
    assert r["fear"]["rate"][39] == 1 and r["fear"]["rate"][53] == 0
    assert r["disgust"]["mean"] == 0
    delta[5, 0] = 0.05
    with pytest.raises(ValueError):
        headroom.saturation(delta, y)
    delta[5, 0] = 0
    delta[2, 53] = 1.1
    with pytest.raises(ValueError):
        headroom.saturation(delta, y)
