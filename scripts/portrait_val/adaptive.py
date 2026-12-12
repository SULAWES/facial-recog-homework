"""Independent, continuous selector for the four fixed Val drafts."""

from pathlib import Path

import numpy as np
from scipy.special import rel_entr

from .protocol import ROOT, digest

ARCHIVE = ROOT / "portrait_val384"
SELECTION = ARCHIVE / "selection.json"
POOL_SHA = "3d7c7a04ffea08a25b94ceb389a23d9918ced2218c09781fce8561c5b21806f2"
REPORT = ROOT / "portrait_val384_adaptive"
CLASSES = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")
NEUTRAL = CLASSES.index("neutral")
STAGES = ("distance", "category", "adaptive")


def code_hashes():
    return {
        name: digest(Path(__file__).with_name(name))
        for name in ("adaptive.py", "adaptive_guard.py", "select_adaptive384.py", "subset384.py")
    }


def js(p, q):
    mid = (p + q) / 2
    return (rel_entr(p, mid) + rel_entr(q, mid)).sum(axis=-1) / 2


def scales(pairs):
    pairs = np.asarray(pairs, float)
    if pairs.shape != (512, 2) or not np.isfinite(pairs).all() or (pairs < 0).any():
        raise ValueError("Expected 512 independent Train JS and AU pairs")
    s = np.quantile(pairs, 0.75, axis=0)
    if (s <= 0).any():
        raise ValueError("Degenerate calibration")
    return s


def score(prob, au, scale, passed):
    """Rows are source, slot 0..3. Use the source margin for both directional terms."""
    prob, au, scale, passed = map(np.asarray, (prob, au, scale, passed))
    if (
        prob.shape != (5, 7)
        or au.shape != (4,)
        or scale.shape != (2,)
        or passed.shape != (4,)
        or passed.dtype != bool
        or not np.isfinite(np.r_[prob.ravel(), au, scale]).all()
        or (prob < 0).any()
        or (prob > 1).any()
        or not np.allclose(prob.sum(1), 1, rtol=0, atol=1e-6)
        or (au < 0).any()
        or (scale <= 0).any()
    ):
        raise ValueError("Invalid independent evidence")
    if not passed.any():
        raise ValueError("No admissible candidate in fixed archive")
    p, q = prob[0], prob[1:]
    k = int(p.argmax())
    margin = float(p[k] - np.partition(p, -2)[-2])
    divergence = js(p, q)
    distance = (5 * divergence / scale[0] + 3 * au / scale[1]) / 8
    reward = margin * q[:, k]
    drift = margin * (k != NEUTRAL) * np.maximum(q[:, NEUTRAL] - p[NEUTRAL], 0)
    costs = dict(
        distance=distance,
        category=distance - reward,
        adaptive=distance - reward + drift,
    )
    slots = {key: int(np.where(passed, c, np.inf).argmin()) for key, c in costs.items()}
    return dict(
        source_class=CLASSES[k],
        confidence_margin=margin,
        js=divergence.tolist(),
        au=au.tolist(),
        reward=reward.tolist(),
        neutral_penalty=drift.tolist(),
        costs={k: v.tolist() for k, v in costs.items()},
        slots=slots,
    )


def evidence(row, prob, scale):
    cs = row["candidates"]
    if [c["slot"] for c in cs] != list(range(4)) or not all(
        c["valid"] and not c["corrected"] for c in cs
    ):
        raise ValueError("Expected the complete four-draft pool")
    allowed = [c["passed"] for c in cs]
    errors = np.asarray([c["errors"] for c in cs])
    result = score(prob, errors[:, 1], scale, allowed)
    # The archived distances also check teacher version, fixed box and slot order.
    np.testing.assert_allclose(result["js"], errors[:, 0], rtol=0, atol=1e-5)
    return dict(
        input=row["input"],
        full_index=row["full_index"],
        png_sha256=[c["sha256"] for c in cs],
        passed=allowed,
        **result,
    )
