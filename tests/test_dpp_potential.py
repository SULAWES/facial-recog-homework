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


def test_matching_motion_and_identity_must_come_from_one_actual_slot():
    def candidate(local, risk=1.0, expression=1.0, gap=0.0):
        return dict(
            local=dict(error=local, presence=1, eye_gap=gap),
            independent=dict(au=0.1, tracked=True, fallback=False),
            scores=dict(risk=risk, expression=expression),
        )

    baseline = candidate(1.0)
    rows = [
        [baseline, candidate(0.5), candidate(2.0), {}],
        [baseline, candidate(0.5, 2), candidate(0.8, 1, 2), {}],
        [baseline, candidate(0.5, gap=0.6), {}, {}],
        [baseline, candidate(0.5), {}, {}],
    ]
    match = np.ones((4, 4), bool)
    match[:3, 0] = False
    error = np.ones(match.shape)
    error[0, 1] = 1.1
    error[:, 3] = np.nan
    vals = potential.missed_actions(
        np.array([0, 1, 1, 6]), match, np.ones_like(match), error, rows, np.zeros(4, int)
    )
    assert vals["all"] == dict(
        available=3, pyfeat=3, local=3, both=2, usable=1, with_libreface=1,
        with_risk=1, with_expression=1, with_both_scores=0,
    )
    assert vals["angry"]["both"] == 0
    assert vals["surprise"]["available"] == 0
