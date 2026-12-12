import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts.portrait_val.motion_rules import (
    apply_step,
    baseline_step,
    basis,
    choose_a,
    fit,
    probe_step,
    response_step,
    verdict,
)


def test_average_rank_only_survivors_no_geometry():
    from scipy.stats import rankdata

    rng = np.random.default_rng(5)
    for _ in range(50):
        e = rng.integers(4, size=(4, 3))
        pool = [
            dict(slot=j, errors=x, passed=j != 1, valid=True, risk=0.8) for j, x in enumerate(e)
        ]
        ids = [0, 2, 3]
        expected = (rankdata(e[ids, :2], axis=0) @ [5, 3]).argmin()
        assert choose_a(pool)["slot"] == ids[expected]
    for x in pool:
        x.update(passed=False)
    assert choose_a(pool) == dict(slot=0, status="privacy_fallback")
    for x in pool:
        x.update(valid=False)
    assert choose_a(pool)["slot"] is None


def test_calibration_constant_columns_and_au_order():
    rng = np.random.default_rng(2)
    au = rng.normal(size=(512, 12))
    au[:65] = 0
    au[:, 0] = 0
    order = [25, 26, 20, 17, 15, 12, 9, 6, 5, 4, 2, 1]
    motion = rng.normal(size=(512, 45))
    b = motion.std(0) / 2
    b[0] = 0
    model = fit(au, motion, b, order)
    np.testing.assert_array_equal(model["low"], np.arange(64))
    np.testing.assert_allclose(model["mu"], np.median(motion[:64], 0))
    assert model["directions"].tolist() == [1, 4, 5, 12, 15]
    np.testing.assert_allclose(np.abs(model["D"]).max(1), 1)
    assert not model["D"][:, 0].any()
    assert not len(basis(np.zeros((10, 6)), motion[:10])[0])


def test_central_difference_sign_drop_whole_pair_and_zero_residual():
    d = np.eye(3, 45)
    b = np.ones(45)
    src = np.array([1.0, 1.0, -1.0, *([0.0] * 9)])
    base = np.zeros(12)

    def measure(x):
        if x[1] < 0:
            raise ValueError("bad minus")
        return x[:12]

    step, info = probe_step(d, b, measure, src, base)
    assert info["keep"] == [0, 2] and info["failures"] == [dict(index=1, reason="bad minus")]
    np.testing.assert_allclose(step[:3], [2**-0.5, 0, -(2**-0.5)])
    assert not probe_step(d, b, measure, base, base)[0].any()
    assert not probe_step(d, b, lambda _: np.full(12, np.nan), src, base)[0].any()
    with pytest.raises(ValueError):
        response_step(d, b, np.zeros((2, 12)), np.zeros((3, 12)), src, base)


def test_mask_box_and_zero_step():
    from scripts.portrait_val.adapter import motion_mask

    a = np.arange(63, dtype=np.float32).reshape(21, 3) / 100
    mask = motion_mask().numpy()
    assert mask.sum() == 45
    b = np.linspace(0, 0.02, 45)
    delta = baseline_step(np.ones(45), np.zeros(45), b)
    assert np.array_equal(delta, b)
    out = apply_step(a, mask, delta, b)
    assert out[~mask].tobytes() == a[~mask].tobytes()
    assert (abs(out[mask].astype(float) - a[mask]) <= b).all()
    assert apply_step(a, mask, delta * 0, b).tobytes() == a.tobytes()
    with pytest.raises(ValueError):
        apply_step(a, mask, b + 1, b)


def test_strict_au_gate_independent_of_js():
    a = dict(errors=[0, 0.2, 0])
    c = dict(valid=True, passed=True, errors=[1, 0.1, 1])
    assert verdict(a, c) == "accepted"
    assert verdict(a, dict(c, errors=a["errors"])) == "au_not_lower"
    assert verdict(a, dict(c, passed=False)) == "identity_screen"
    assert verdict(a, dict(valid=False, failure="no_face")) == "no_face"


def test_motion_guard():
    code = """
from scripts.portrait_val.motion_guard import isolate_motion
isolate_motion()
from scripts.portrait_val import motion384
for stmt in ['import facial_recog.evaluation', 'import facial_recog.models.face_id',
             'import facial_recog.models.fer', 'import scripts.portrait_val.score384',
             'import scripts.portrait_val.score_motion384',
             'open("outputs/reports/val/portrait_val384/evaluation/predictions.npz")',
             'open("outputs/reports/val/portrait_val384_motion/evaluation/results.json")',
             'open("outputs/reports/val/portrait_val384_adaptive/teacher.npz")',
             'open("outputs/reports/val/controlnet_organs512_subset384/joint.npz")',
             'open("checkpoints/fer/model.pt")']:
    try: exec(stmt)
    except PermissionError: continue
    raise AssertionError(stmt)
"""
    subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parents[1], check=True)
