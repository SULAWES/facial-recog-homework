import numpy as np
import pytest

from scripts.portrait_val.dpp import expression_audit as audit


def test_action_moments_are_paired_and_invariant_to_nonparticipants():
    a = np.array([1., 3., 2., -2., 3.])
    b = np.array([2., 1., 4., -2., -5.])
    valid = np.array([True] * 4 + [False])
    boot = audit.Paired([0, 0, 1, 2, 2], [3., 3., 3., 3., 7.])
    r = audit.association(boot, a, b, valid)
    assert r["n"] == 4 and r["decreased"] == 3 and r["geom_decreased"] == 3
    assert r["conditional"]["mean"] == 1
    assert r["pearson"]["mean"] == pytest.approx(np.corrcoef(a[:4], b[:4])[0, 1])
    zero = audit.association(boot, np.zeros_like(a), b, valid)
    assert zero["conditional"]["mean"] is None and zero["pearson"]["mean"] is None


def test_stresses_use_source_only_and_mask_unreliable_iris():
    x = np.random.default_rng(4).normal(0, 1, size=(100, 3, 26))
    data = dict(
        native=x, tracked=np.ones((100, 3), bool), visible=np.ones((100, 26)),
        blend_labels=np.array(["mouthPucker"]), blend=x[:, :, :1],
    )
    data["visible"][:30, 6:10] = 0
    data["tracked"][:10, 0] = False
    g = audit.stresses(data)
    assert g["side_gaze"][0].sum() == 7 and not g["side_gaze"][0][:30].any()
    assert g["asymmetric"][0].sum() == g["mouth_open"][0].sum() == 9
    assert g["asymmetric"][2] and not g["narrow"][2]
    x[:, 1:] = -10000
    data["tracked"][:, 1:] = False
    h = audit.stresses(data)
    for k, (mask, _, _, _) in g.items():
        np.testing.assert_array_equal(mask, h[k][0])


def test_direction_and_error_have_different_definitions():
    x = np.tile([[0.25, -0.08, 0.50]], (10, 1))
    d = dict(columns=np.array(["Original", "A", "B"]))
    common = np.ones(10, bool)
    zeros = np.zeros((10, len(audit.AUS)))
    segments = dict(side_gaze=(common, x, True, 0.1))
    errors = {"native." + region: abs(x - x[:, :1]) for _, _, region in audit.PAIRS}
    boot = audit.Paired(np.arange(10), np.ones(10))
    result = audit.comparison(
        d, errors, common, {"A": zeros, "B": zeros}, segments, boot, "A", "B"
    )
    gaze = result["stresses"]["side_gaze"]
    assert gaze["direction"]["change"]["mean"] == 1.
    assert gaze["change"]["mean"] == pytest.approx(-0.08)
    assert "improved" not in gaze["direction"]
