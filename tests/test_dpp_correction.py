import numpy as np
import pytest
import torch

from scripts.portrait_val.adapter import motion_mask
from scripts.portrait_val.anon import motion
from scripts.portrait_val.dpp import correction, validate_correction


def inputs():
    j = np.zeros((2, 45, 26))
    j[:, 0, 0] = 1
    j[:, 1, 1] = [1, -1]
    return j, np.ones(26), np.ones((3, 26)), np.zeros((3, 45))


def test_ridge_update_respects_remaining_range_visibility_and_consistency():
    j, scale, diff, pos = inputs()
    params = correction.moments(j, scale)
    visible = np.ones_like(diff)
    visible[2, 0] = 0
    pos[1, 0] = 0.98
    step = correction.adjustment(params, diff, visible, pos)
    np.testing.assert_allclose(step[:, 0], [0.40, 0.02, 0])
    np.testing.assert_equal(step[:, 1:], 0)
    # A noisy direction with the same population mean must be discounted.
    j[:, 0, 0] = [-1, 3]
    noisy = correction.moments(j, scale)
    smaller = correction.adjustment(noisy, diff, visible, pos)
    assert 0 < smaller[0, 0] < step[0, 0]
    with pytest.raises(ValueError):
        correction.adjustment(noisy, diff, visible - 1, pos)
    scale[0] = np.nan
    with pytest.raises(ValueError):
        correction.moments(j, scale)


def test_only_permitted_motion_coordinates_are_modified():
    j, scale, diff, _ = inputs()
    model = motion.Adapter(torch.zeros(1), torch.ones(1), torch.full((21, 3), 0.1), 8)
    x = torch.tensor(diff, dtype=torch.float)
    params = correction.moments(j, scale)
    delta = torch.zeros(3, 21, 3)
    revised = correction.refine(params, model, delta, x, torch.zeros_like(x), x)
    assert model.relative(revised)[:, 0].tolist() == pytest.approx([-0.40] * 3)
    assert not revised[:, ~motion_mask()].count_nonzero()
    assert not delta.count_nonzero()


def test_eye_followup_keeps_cost_for_unintended_mouth_motion():
    j, scale, diff, pos = inputs()
    j[:, 0, -1] = 1
    j[:, 2, -2] = 1
    params = correction.moments(j, scale)
    eyes = validate_correction.eyes_only(params)
    np.testing.assert_array_equal(params["second"], eyes["second"])
    assert eyes["mean"][0, 0] == 0.35
    assert params["mean"][0, -1] == 1 and eyes["mean"][0, -1] == 0
    step = correction.adjustment(eyes, diff, np.ones_like(diff), pos)
    assert 0 < step[0, 0] < 0.35
    np.testing.assert_equal(step[:, 2], 0)
    diff[:, :10] = 0
    np.testing.assert_equal(correction.adjustment(eyes, diff, np.ones_like(diff), pos), 0)


def test_internal_entry_requires_reliable_gain_and_bounded_side_effects():
    x = dict(change=dict(mean=0))
    local = dict(before=dict(mean=0.20), after=dict(mean=0.17), change=dict(ci95=[-0.04, -0.01]))
    table = dict(local=local, cosine=x, au_mae=x, vit=x)
    assert validate_correction.eligible(table)
    for k, gain in (("vit", -0.03), ("au_mae", 0.0009), ("cosine", 0.006)):
        table[k] = dict(change=dict(mean=gain))
        assert not validate_correction.eligible(table)
        table[k] = x
    local["change"]["ci95"][1] = 0
    assert not validate_correction.eligible(table)
