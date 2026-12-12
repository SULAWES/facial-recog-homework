"""Change only the six-dimensional solver. Same ridge, target and physical bounds as C."""

import numpy as np
from scipy.optimize import LinearConstraint, minimize

from .motion_rules import LIMIT, RIDGE, apply_step, array, response_step

OPTIONS = dict(ftol=1e-10, maxiter=160)
FEAS_TOL = 1e-7
OBJ_TOL = 1e-8


def solve_cplus(d, b, plus, minus, source, base):
    d = np.asarray(d, float)
    if d.ndim != 2 or len(d) > 6:
        raise ValueError("Invalid direction matrix")
    k = len(d)
    d, b = array(d, (k, 45)), array(b, (45,))
    plus, minus = array(plus, (k, 12)), array(minus, (k, 12))
    r = array(source, (12,)) - array(base, (12,))
    if (b < 0).any():
        raise ValueError("Negative bounds")
    if k == 0:
        return np.zeros(0), np.zeros(45), "no_directions"
    j = ((plus - minus) / 2).T
    h = j.T @ j + RIDGE * np.eye(k)
    q = j.T @ np.clip(r, -LIMIT, LIMIT)

    def scale(c):
        return max(1.0, np.linalg.norm(c), np.max(abs(c @ d)))

    def obj(c):
        return 0.5 * c @ h @ c - q @ c

    raw = np.linalg.solve(h, q)
    s = scale(raw)
    old = raw / s
    old_step = b * ((raw @ d) / s)
    if s == 1:
        return old, old_step, "unchanged"
    try:
        result = minimize(
            obj,
            old.copy(),
            jac=lambda c: h @ c - q,
            method="SLSQP",
            constraints=[
                LinearConstraint(d.T, -1.0, 1.0),
                dict(type="ineq", fun=lambda c: 1.0 - c @ c, jac=lambda c: -2.0 * c),
            ],
            options=OPTIONS.copy(),
        )
    except (FloatingPointError, np.linalg.LinAlgError):
        return old, old_step, "solver_fallback"
    c = result.x
    if not result.success or not np.isfinite(c).all() or scale(c) > 1 + FEAS_TOL:
        return old, old_step, "solver_fallback"
    c = c / scale(c)
    if obj(c) > obj(old) + OBJ_TOL:
        return old, old_step, "objective_fallback"
    return c, b * np.clip(c @ d, -1.0, 1.0), "solved"


def reuse_png(exp, prior):
    archived = np.asarray(prior["expression"], dtype=np.float32).reshape(21, 3)
    return (
        "png" in prior
        and exp.shape == archived.shape
        and exp.dtype == archived.dtype
        and exp.tobytes() == archived.tobytes()
    )


def solve_row(a, record, train, mask):
    probe = record["probe"]
    keep = probe["keep"]
    if keep != sorted(set(keep)) or any(i < 0 or i >= len(train["D"]) for i in keep):
        raise ValueError("Misaligned probe pairs")
    d = train["D"][keep]
    b = train["b"]
    n = len(keep)
    p, m = [np.array(probe[key], float).reshape(n, 12) for key in ("plus", "minus")]
    src, base = record["f_source"], record["f_base"]
    old = record["C"]
    initial = np.asarray(a["expression"], np.float32).reshape(21, 3)
    step0 = response_step(d, b, p, m, src, base)
    np.testing.assert_allclose(step0, old["step"], rtol=1e-10, atol=1e-14)
    old_exp = apply_step(initial, mask, step0, b)
    if old_exp.tobytes() != np.array(old["expression"], np.float32).tobytes():
        raise ValueError("Old float32 expression differs")
    c, step, status = solve_cplus(d, b, p, m, src, base)
    exp = apply_step(initial, mask, step, b)
    j = ((p - m) / 2).T
    target = np.clip(np.subtract(src, base), -LIMIT, LIMIT)
    raw = np.linalg.solve(j.T @ j + RIDGE * np.eye(n), j.T @ target)
    c0 = raw / max(1.0, np.linalg.norm(raw), np.max(abs(raw @ d)))

    def audit(v):
        err = j @ v - target
        return dict(
            coef=v.tolist(),
            linear=(j @ v).tolist(),
            objective=float(err @ err + RIDGE * (v @ v)),
            norm_violation=float(max(0, np.linalg.norm(v) - 1)),
            box_violation=float(max(0, np.max(abs(v @ d)) - 1)),
        )

    before, after = audit(c0), audit(c)
    if (
        after["objective"] > before["objective"] + 2 * OBJ_TOL
        or max(after["norm_violation"], after["box_violation"]) > 1e-12
    ):
        raise ValueError("Unacceptable constrained solution")
    if status == "no_directions" or np.array_equal(exp, initial):
        action = "base"
    elif reuse_png(exp, old):
        action = "reuse"
    else:
        action = "render"
    return dict(
        status=status,
        action=action,
        C=before,
        Cplus=after,
        step=step.tolist(),
        expression=exp.ravel().tolist(),
    )
