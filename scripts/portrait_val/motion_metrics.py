"""Post-freeze reporting helpers. Shared image weights and paired identity draws."""

import numpy as np


class Paired:
    def __init__(self, labels, w):
        self.w = np.asarray(w, float)
        ids, self.idx = np.unique(labels, return_inverse=True)
        if self.w.shape != self.idx.shape or not np.isfinite(self.w).all() or (self.w <= 0).any():
            raise ValueError("Invalid sample weights")
        self.draw = np.random.default_rng(42).integers(len(ids), size=(5000, len(ids)))
        self.n = len(ids)

    def ratio(self, x, mask=None):
        """Point estimate followed by the same 5,000 cluster draws for every arm."""
        x = np.asarray(x, float)
        if x.shape != self.w.shape or not np.isfinite(x).all():
            raise ValueError("Unaligned metric")
        w = self.w if mask is None else self.w * mask

        def aggregate(v):
            totals = np.bincount(self.idx, weights=v, minlength=self.n)
            return np.r_[totals.sum(), totals[self.draw].sum(1)]

        num, den = aggregate(x * w), aggregate(w)
        return np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)


def estimate(samples):
    valid = samples[1:][np.isfinite(samples[1:])]
    return dict(
        mean=float(samples[0]) if np.isfinite(samples[0]) else None,
        ci95=np.percentile(valid, [2.5, 97.5]).tolist() if len(valid) else None,
        valid_draws=len(valid),
    )


def transitions(y, before, after, subset):
    """Unweighted matched counts, always on the indicated input subset."""
    if not (y.shape == before.shape == after.shape == subset.shape and subset.dtype == bool):
        raise ValueError("Unaligned transition inputs")
    a, b = before == y, after == y
    return dict(
        n=int(subset.sum()),
        before=int((subset & a).sum()),
        after=int((subset & b).sum()),
        rescued=int((subset & ~a & b).sum()),
        lost=int((subset & a & ~b).sum()),
    )


def decision_slots(records, key, column):
    accepted = np.array([r[key]["accepted"] for r in records], bool)
    eligible = np.array([r[key]["valid"] and r[key]["passed"] for r in records], bool)
    if np.any(accepted & ~eligible):
        raise ValueError("Accepted invalid edit")
    return np.where(eligible, column, 0), np.where(accepted, column, 0)
