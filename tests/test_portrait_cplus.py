import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.portrait_val import cplus_rules as cp
from scripts.portrait_val.motion_rules import apply_step, response_step


def problem(x=(2, 1), shared=False):
    d = np.eye(2, 45)
    if shared:
        d[:, 0] = 1
    p = np.eye(2, 12)
    src = np.zeros(12)
    src[:2] = x
    return d, np.linspace(0.001, 0.02, 45), p, -p, src, np.zeros(12)


def test_unscaled_and_degenerate():
    for x in [(0, 0), (0.3, 0.1)]:
        args = problem(x)
        _, step, status = cp.solve_cplus(*args)
        assert status == "unchanged"
        np.testing.assert_array_equal(step, response_step(*args))
    d, b, p, m, x, y = problem()
    p[:] = m[:] = 1e-12
    assert not cp.solve_cplus(d, b, p, m, x, y)[1].any()
    assert cp.solve_cplus(d[:0], b, p[:0], m[:0], x, y)[2] == "no_directions"
    p[:] = 0
    p[:, 0] = 1
    coef, _, _ = cp.solve_cplus(d, b, p, -p, x, y)
    assert np.isfinite(coef).all() and coef[0] == pytest.approx(coef[1])


def test_l2_and_box_separately_active():
    args = problem()
    c, step, status = cp.solve_cplus(*args)
    assert status == "solved" and np.linalg.norm(c) == pytest.approx(1)
    assert max(abs(c @ args[0])) < 1
    args = problem((1.4, 0.8), shared=True)
    c, step, status = cp.solve_cplus(*args)
    assert status == "solved" and np.linalg.norm(c) < 1
    assert max(abs(c @ args[0])) == pytest.approx(1)
    assert np.all(abs(step) <= args[1])
    np.testing.assert_allclose(c, [0.5 + 0.3 / 1.1, 0.5 - 0.3 / 1.1], atol=1e-5)
    assert not np.allclose(step, response_step(*args))


@pytest.mark.parametrize(
    "x,ok,reason",
    [
        ([0, 0], False, "solver_fallback"),
        ([1.000001, 0], True, "solver_fallback"),
        ([np.nan, 0], True, "solver_fallback"),
        ([0, 0], True, "objective_fallback"),
    ],
)
def test_bad_solve_keeps_old_step(monkeypatch, x, ok, reason):
    args = problem()

    def fake(fun, start, **kw):
        np.testing.assert_allclose(start, np.array([2, 1]) / np.sqrt(5))
        return SimpleNamespace(x=np.array(x), success=ok)

    monkeypatch.setattr(cp, "minimize", fake)
    _, step, status = cp.solve_cplus(*args)
    assert status == reason
    np.testing.assert_array_equal(step, response_step(*args))


def test_invalid_problem():
    d, b, p, m, x, y = problem()
    for args in [
        (d, -b, p, m, x, y),
        (d, b, p[:1], m, x, y),
        (d, b, p, m, x + np.inf, y),
        (np.eye(7, 45), b, p, m, x, y),
    ]:
        with pytest.raises(ValueError):
            cp.solve_cplus(*args)


def test_reuse_is_bit_exact_and_independent_of_final_gate():
    d, b, p, m, x, y = problem((0.2, 0.3))
    mask = (np.arange(63) < 45).reshape(21, 3)
    initial = np.zeros((21, 3), np.float32)
    step = response_step(d, b, p, m, x, y)
    exp = apply_step(initial, mask, step, b)
    a = dict(expression=initial.ravel().tolist())
    c = dict(
        step=step.tolist(),
        expression=exp.ravel().tolist(),
        png="7/C.png",
        accepted=False,
        final_sha256="A",
    )
    r = dict(probe=dict(keep=[0, 1], plus=p, minus=m), f_source=x, f_base=y, C=c)
    assert cp.solve_row(a, r, dict(D=d, b=b), mask)["action"] == "reuse"
    exp[-1, -1] = -0.0
    assert not cp.reuse_png(exp, c)
    c["step"][0] += 1e-4
    with pytest.raises(AssertionError):
        cp.solve_row(a, r, dict(D=d, b=b), mask)


def test_generation_access():
    code = """
from scripts.portrait_val.cplus_guard import isolate_cplus
isolate_cplus()
from scripts.portrait_val import cplus384
for stmt in ['import facial_recog.evaluation', 'import facial_recog.models.face_id',
             'import facial_recog.models.fer', 'import scripts.portrait_val.score_cplus384',
             'open("outputs/reports/val/portrait_val384_motion/evaluation/predictions.npz")',
             'open("outputs/reports/val/portrait_val384_motion/selection.json","r+")',
             'open("outputs/reports/val/portrait_val384_cplus/evaluation/results.json")',
             'open("outputs/reports/val/portrait_val384_cplus/labels.json")',
             'open("outputs/reports/val/portrait_val384/evaluation/results.json")',
             'open("outputs/val/anonymized/portrait_val384_motion/0/B.png")',
             'open("checkpoints/face_id/model.pt")', 'open("checkpoints/fer/model.pt")']:
    try: exec(stmt)
    except PermissionError: continue
    raise AssertionError(stmt)
"""
    subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parents[1], check=True)


def test_energy_includes_fallback_with_original_weight():
    from scripts.portrait_val.score_cplus384 import gain

    residual = np.array([[4.0], [1.0]])
    delta = np.array([[2.0], [0.0]])
    w = np.array([1.0, 2.0])
    assert gain(residual, delta, w) == pytest.approx(1 - 6 / 18)
    with pytest.raises(ValueError):
        gain(residual, delta[:1], w)
    delta[1] = np.nan
    with pytest.raises(ValueError):
        gain(residual, delta, w)


def test_formal_columns_use_raw_c_or_new_inference():
    from scripts.portrait_val.score_cplus384 import merge_columns

    old = np.arange(9).reshape(3, 3)
    new = np.full((3, 1), 42)
    actions = ["reuse", "render", "base"]
    actual = merge_columns(old, new, actions)
    np.testing.assert_array_equal(actual, [[0, 2, 2], [3, 5, 42], [6, 8, 6]])
    with pytest.raises(ValueError):
        merge_columns(old, new[1:], actions)
