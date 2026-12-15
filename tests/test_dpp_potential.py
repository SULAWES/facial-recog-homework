import numpy as np
import pytest

from scripts.portrait_val.dpp import potential


def test_padded_slots_never_contribute_to_a_ceiling_or_to_exposure():
    labels = np.arange(7)
    y = labels.copy()
    valid = np.ones((7, 4), bool)
    valid[:5, 2:] = False
    match = np.ones_like(valid)
    match[:6, :2] = False
    hit = np.zeros_like(valid)
    hit[:5, :2] = True
    cosine = np.zeros_like(valid, float)
    cosine[:5, :2] = 1
    selected = np.array([0] * 5 + [2, 0])
    initial = np.zeros(7, int)

    def audit():
        return potential.summary(
            labels, y, np.repeat(match[:, :, None], 5, axis=2), match, cosine, hit,
            valid, selected, initial,
        )

    r = audit()
    assert r["proposals"] == 18
    for k in ("ecr", "macro", "joint", "safe", "mean_peak_5"):
        assert r["metrics"][k]["mean"] == pytest.approx(2 / 7)
    assert r["metrics"]["tar_min"]["mean"] == pytest.approx(5 / 7)
    assert r["expansion"]["joint"]["expanded"]["became_true"] == 1
    assert r["expansion"]["joint"]["change"]["mean"] == pytest.approx(1 / 7)
    selected[0] = 2
    with pytest.raises(ValueError, match="Unattempted"):
        audit()
    selected[0] = 1
    with pytest.raises(ValueError, match="first-pair"):
        audit()
