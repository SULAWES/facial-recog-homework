"""Fixed-person Val experiment. Pure selection and float64 motion arithmetic."""

import numpy as np

DIRECTIONS = (1, 4, 5, 12, 15, 25)
EPS = 1e-8
RIDGE = 0.1
GAIN = 0.5
LIMIT = 2.0


def array(x, shape):
    v = np.asarray(x, dtype=np.float64)
    if v.shape != shape or not np.isfinite(v).all():
        raise ValueError(f"Expected finite {shape}, got {v.shape}")
    return v


def choose_a(candidates):
    if [c["slot"] for c in candidates] != list(range(4)):
        raise ValueError("Wrong draft order")
    valid = [c for c in candidates if c["valid"]]
    eligible = [c for c in valid if c["passed"]]
    if not eligible:
        if not valid:
            return dict(slot=None, status="no_complete_candidate")
        c = min(valid, key=lambda r: (r["risk"], r["slot"]))
        return dict(slot=c["slot"], status="privacy_fallback")
    x = array([c["errors"][:2] for c in eligible], (len(eligible), 2))
    # Average ranks, restricted to survivors. Input order breaks remaining ties.
    rank = (x[:, None] > x).sum(1) + 0.5 * (1 + (x[:, None] == x).sum(1))
    score = rank @ [5, 3]
    i = int(score.argmin())
    return dict(slot=eligible[i]["slot"], status="ok", cost=float(score[i]))


def verdict(base, candidate):
    if not candidate["valid"]:
        return candidate["failure"]
    if not candidate["passed"]:
        return "identity_screen"
    if candidate["errors"][1] >= base["errors"][1]:
        return "au_not_lower"
    return "accepted"


def standardize(x, mean, std):
    x = np.asarray(x, dtype=np.float64)
    mean, std = array(mean, x.shape[-1:]), array(std, x.shape[-1:])
    if not np.isfinite(x).all() or (std < 0).any():
        raise ValueError("Invalid reference statistics")
    return np.divide(x - mean, std, out=np.zeros_like(x), where=std >= EPS)


def basis(u, z):
    n = len(u)
    if not n:
        raise ValueError("Missing reference rows")
    u, z = array(u, (n, 6)), array(z, (n, 45))
    d = np.linalg.solve(u.T @ u / n + RIDGE * np.eye(6), u.T @ z / n)
    peak = np.max(np.abs(d), axis=1, keepdims=True)
    use = peak[:, 0] > EPS
    return array(d[use] / peak[use], (int(use.sum()), 45)), np.flatnonzero(use)


def fit(au, motion, b, order):
    au, motion, b = array(au, (512, 12)), array(motion, (512, 45)), array(b, (45,))
    if len(set(order)) != 12 or (b < 0).any():
        raise ValueError("Invalid AU order or bounds")
    cols = [list(order).index(k) for k in DIRECTIONS]
    mean, std = au.mean(0), au.std(0)
    u = standardize(au, mean, std)[:, cols]
    z = standardize(motion, motion.mean(0), 2 * b)
    d, keep = basis(u, z)
    low = np.argsort(np.abs(au).mean(1), kind="stable")[:64]
    return dict(
        mean=mean,
        std=std,
        b=b,
        mu=np.median(motion[low], axis=0),
        low=low,
        D=d,
        directions=np.array(DIRECTIONS)[keep],
        order=np.array(order),
    )


def baseline_step(proxy, mu, b):
    b = array(b, (45,))
    if (b < 0).any():
        raise ValueError("Negative bound")
    return np.clip(GAIN * (array(proxy, (45,)) - array(mu, (45,))), -b, b)


def response_step(d, b, plus, minus, source, base):
    k = len(d)
    d, b = array(d, (k, 45)), array(b, (45,))
    plus, minus = array(plus, (k, 12)), array(minus, (k, 12))
    r = np.clip(array(source, (12,)) - array(base, (12,)), -LIMIT, LIMIT)
    if (b < 0).any() or k > 6:
        raise ValueError("Invalid probe contract")
    if not k:
        return np.zeros_like(b)
    j = ((plus - minus) / 2).T
    c = np.linalg.solve(j.T @ j + RIDGE * np.eye(k), j.T @ r)
    z = c @ d
    return array(b * (z / max(1.0, np.linalg.norm(c), np.max(np.abs(z)))), (45,))


def probe_step(d, b, measure, source, base):
    """A failed half-pair never leaves a dangling row in the response matrix."""
    d, b = array(d, (len(d), 45)), array(b, (45,))
    keep, failures, plus, minus = [], [], [], []
    for j, v in enumerate(d):
        try:
            p = array(measure(b * v), (12,))
            m = array(measure(-b * v), (12,))
        except ValueError as error:
            failures.append(dict(index=j, reason=str(error)))
            continue
        keep.append(j)
        plus.append(p)
        minus.append(m)
    shape = (len(keep), 12)
    step = response_step(
        d[keep], b, np.asarray(plus).reshape(shape), np.asarray(minus).reshape(shape), source, base
    )
    return step, dict(
        keep=keep,
        failures=failures,
        plus=np.asarray(plus).tolist(),
        minus=np.asarray(minus).tolist(),
    )


def apply_step(initial, mask, step, b):
    """Round only at the model boundary. Round inward at a float32 box edge."""
    a = np.asarray(initial)
    mask = np.asarray(mask)
    if (
        a.shape != (21, 3)
        or a.dtype != np.float32
        or not np.isfinite(a).all()
        or mask.dtype != bool
        or mask.shape != a.shape
        or mask.sum() != 45
    ):
        raise ValueError("Wrong expression or motion mask")
    step, b = array(step, (45,)), array(b, (45,))
    if (b < 0).any() or (np.abs(step) > b).any():
        raise ValueError("Step outside frozen bounds")
    out = a.copy()
    ref = a[mask]
    x = (ref.astype(float) + step).astype(np.float32)
    over = np.abs(x.astype(float) - ref) > b
    x[over] = np.nextafter(x[over], ref[over])
    if not np.isfinite(x).all() or (np.abs(x.astype(float) - ref) > b).any():
        raise ValueError("Unrepresentable step")
    out[mask] = x
    return out
