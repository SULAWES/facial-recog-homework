import numpy as np
import pytest

from scripts.portrait_val.dpp.diagnose import strata, upper


def test_oracle_requires_same_image_and_slot_and_preserves_denominators():
    # Two perfect candidates per row, but only the pair in row 0 can pass privacy.
    y = np.arange(7)[:, None].repeat(5, axis=1)
    pred = y[:, None].repeat(4, axis=1)
    pred[:, :2] = (pred[:, :2] + 1) % 7
    z = np.zeros((7, 4))
    z[:, 2:] = 1
    z[0, 3] = 0
    d = dict(pred_cls=pred, cosine=z, top1_hit=np.zeros_like(z, bool),
             ref_au=np.zeros((7, 1)), au=z[:, :, None].copy())
    report = upper(d, np.arange(7), y, np.zeros(7, int), np.ones(7), 4)
    assert report["ecr"] == report["macro"] == 1
    assert report["joint"] == pytest.approx(1 / 7)
    assert report["tar_min"] == report["released_joint"] == 0
    assert report["safe_missed_ecr"] == report["strict_missed"] == 1
    d["au"][0, 3] = 1
    report = upper(d, np.arange(7), y, np.zeros(7, int), np.ones(7), 4)
    assert report["strict_missed"] == 0
    assert report["safe_missed"] == 1


def test_soft_and_argmax_groups_are_separate_partitions():
    v = np.eye(7)
    p = v.copy()
    p[0] = v[1]
    d = strata(dict(vit7=v, plus7=p, g=np.linspace(0, 1, 7)))
    assert d["argmax_different"][0] and d["low"][0]
    assert d["argmax_same"][-1] and d["high"][-1]
    assert np.all(np.stack([d[k] for k in ("low", "medium", "high")]).sum(0) == 1)
