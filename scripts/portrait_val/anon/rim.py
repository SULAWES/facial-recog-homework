"""D+ donor scale, profile registration, jaw support and lighting.

Never copy original inner-face appearance. Use a common source matte for all
proxies, so changing partners cannot change the allowed edit region.
"""

import cv2
import numpy as np
import torch

from ..adapter import eye_map
from ..direct_composite import FACE, smooth
from ..selector import detect
from . import fusion

NECK = 14  # BiSeNet's CelebAMask-HQ label order


def alignment(src, tgt, src_pts, tgt_pts):
    """Decoded proxy -> locked canvas, with a robust face-size and profile adjustment."""
    matrix = eye_map(src, tgt)
    pivot = tgt[:2].mean(0)
    ratio = np.linalg.norm(matrix[0, :2])
    # Use the donor's head proportions rather than forcing the exact source eye span.
    pairs = np.array([[234, 454], [10, 152], [93, 323], [172, 397]])
    dst = np.linalg.norm(tgt_pts[pairs[:, 0]] - tgt_pts[pairs[:, 1]], axis=1)
    org = np.linalg.norm(src_pts[pairs[:, 0]] - src_pts[pairs[:, 1]], axis=1)
    face_ratio = np.median(dst / np.maximum(org * ratio, 1.0))
    scale = float(np.clip(1.04 * face_ratio**0.66, 0.94, 1.15))
    matrix[:, 2] = pivot + scale * (matrix[:, 2] - pivot)
    matrix[:, :2] *= scale
    # On profiles the eye midpoint can be far behind the visible nose tip.
    axis = tgt[1] - tgt[0]
    span = np.linalg.norm(axis)
    axis = axis / span
    yaw = abs((tgt[2] - pivot) @ axis) / span
    nose = matrix[:, :2] @ src[2] + matrix[:, 2]
    delta = (tgt[2] - nose) @ axis
    shift = float(smooth((yaw - 0.28) / 0.38) * np.clip(delta, -0.36 * span, 0.36 * span))
    matrix[:, 2] += shift * axis
    if not np.isfinite(matrix).all() or np.linalg.det(matrix[:, :2]) <= 0:
        raise ValueError("Invalid donor alignment")
    return cv2.invertAffineTransform(matrix).astype(np.float32), scale, shift


def geometry(sample, pixels, driver, detector):
    try:
        pose = detect(detector, pixels)
        matrix, scale, shift = alignment(
            pose.five_points, sample["five"], pose.landmarks[:, :2], sample["points"]
        )
        fallback = False
    except ValueError:
        matrix, scale, shift = driver.astype(np.float32), 1.0, 0.0
        fallback = True
    return matrix, dict(map_fallback=fallback, scale=scale, shift=shift, matrix=matrix.tolist())


def support(sample, source, prior):
    """Narrow extension only into semantic neck, away from hair, clothing and the scene."""
    span = float(np.linalg.norm(sample["five"][1] - sample["five"][0]))
    visible = fusion.visible_face(source, sample["inner"] >= 128)
    if not visible.any():
        raise ValueError("Missing source face")
    neck = source == NECK
    reach = float(np.clip(0.19 * span, 8, 18))
    gap = fusion.distance(~visible)
    extension = neck & (gap < reach)
    # Feather from the new boundary once. Multiplying two ramps would leave a
    # trough exactly over the original jaw. Opaque lenses remain holes.
    joined = (prior > 0) | extension
    ramp = smooth((fusion.distance(joined) - 0.35) / np.clip(0.15 * span, 7, 14))
    return np.maximum(prior, np.rint(255 * ramp).astype(np.uint8))


def edges(sample, labels, fixed):
    """Transfer the donor's jaw-to-neck transition and keep reliable detail at the rim."""
    src, proxy = labels
    mask = support(sample, src, fixed["alpha"])
    actual = np.isin(proxy, [*FACE, NECK])
    # Use additional donor detail only near the jaw. Keep B2's wider erosion
    # against stray hair strands near the temples and forehead.
    band = smooth(1 - fusion.distance(src != NECK) / 23.0)
    detail = smooth((fusion.distance(actual) - 3.0) / 10.0)
    mix = np.maximum(detail * band, fixed["mix"] / 255)
    hair_guard = smooth((fusion.distance(proxy != 17) - 3.0) / 11.0)
    mix = np.minimum(mix, hair_guard)
    # Limit colour transfer in the core. Keep it for monochrome and strongly tinted scenes.
    colour = fixed["colour"]
    exceptional = max(1 - colour[6], float(smooth((np.ptp(colour[3:6]) - 0.10) / 0.11)))
    dist = fusion.distance(mask > 0)
    interior = smooth((dist - 4) / 24)
    gain = 1.0 - 0.66 * (1.0 - exceptional) * interior
    region = mask > 0
    return (
        dict(
            **{k: fixed[k] for k in ("src", "colour", "pad", "shift", "tint")},
            alpha=mask,
            mix=np.rint(mix * 255).astype(np.uint8),
            gain=gain.astype(np.float32),
        ),
        dict(
            neck=int(((src == NECK) & region).sum()),
            gap=float((1 - mix[region]).mean()),
            gain=float(gain[region].mean()),
            extra=int((region & (fixed["alpha"] == 0)).sum()),
        ),
    )


def blend(portrait, batch):
    """Compute both colour harmonizations before blending on an identical support."""
    full = fusion.compose(portrait, batch, "B2")
    soft = fusion.compose(portrait, batch, "B1")
    return torch.lerp(soft, full, batch["gain"][:, None]).clamp(0, 1)
