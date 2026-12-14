"""Semantic coverage and a differentiable, bounded-support three-band compositor.

All colour and matte parameters are fixed on the *uncorrected* renderer output.
The same Torch implementation serves training, B+ and D. All images are RGB.
"""

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from ..direct_composite import FACE, features, skin_shift, smooth

LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def distance(region):
    return cv2.distanceTransform(region.astype(np.uint8), cv2.DIST_L2, 5)


def visible_face(labels, inner):
    """Use the oval as an anchor, never as the upper bound of the face."""
    region = np.isin(labels, [*FACE, 6])
    count, components = cv2.connectedComponents(region.astype(np.uint8))
    overlap = np.bincount(components[inner].ravel(), minlength=count)
    keep = overlap >= max(12, 0.002 * inner.sum())
    keep[0] = False
    return keep[components]


def protected_lenses(src, labels, visible, span):
    """Keep dark sunglasses. On transmissive lenses protect frames, replace eyes."""
    glasses = (labels == 6) & visible
    if glasses.sum() < 16:
        return glasses, False
    lum = src @ LUMA
    skin = (labels == 1) & visible
    mid = np.median(lum[skin]) if skin.any() else 128
    shade = np.median(lum[glasses]) < min(110, 0.62 * mid)
    if shade:
        return glasses, True
    # A continuous thin rim avoids showing isolated pieces of the original lens.
    return glasses & (distance(glasses) <= np.clip(0.026 * span, 1.5, 3.2)), False


def extend_skin(donor, safe):
    """Normalized convolution on eroded donor skin. Expand the scale in large gaps."""
    weight = safe.astype(np.float32)[..., None]
    field = np.concatenate([donor * weight, weight], axis=2)
    field = cv2.resize(field, (64, 64), interpolation=cv2.INTER_AREA)
    avg = donor[safe].mean(0).astype(np.float32)
    for sigma in (7.0, 3.0):
        blurred = cv2.GaussianBlur(field, (0, 0), sigma)
        w = blurred[..., 3:]
        confidence = smooth(w / 0.09)
        avg = avg * (1 - confidence) + confidence * blurred[..., :3] / np.maximum(w, 1e-5)
    pad = cv2.resize(avg, (256, 256), interpolation=cv2.INTER_CUBIC)
    return np.rint(pad).clip(0, 255).astype(np.uint8)


def illuminant(src, donor, common):
    """Robust affine lighting plane and a global chroma offset. No source texture field."""
    coeff = np.zeros(7, np.float32)
    coeff[-1] = 1
    if common.sum() < 64:
        return coeff
    y, x = np.nonzero(common)
    a, b = src[common].astype(np.float32), donor[common].astype(np.float32)
    la, lb = a @ LUMA, b @ LUMA
    chroma = np.percentile(np.ptp(src.reshape(-1, 3), axis=1), 90)
    saturation = float(smooth((chroma - 3) / 20))
    # A tinted monochrome image can still have a nonzero channel range.
    cast = a - la[:, None]
    variation = float(np.median(np.abs(cast - np.median(cast, axis=0))))
    saturation *= float(smooth(variation / 3.0)) if variation > 0.1 else 1.0
    # Match an overall cast (including tinted monochrome) without transferring details.
    diff = np.median((a - la[:, None]) - saturation * (b - lb[:, None]), axis=0)
    design = np.column_stack([np.ones(len(x)), (x - 127.5) / 128, (y - 127.5) / 128])
    shift = la - lb
    fit = np.array([np.median(shift), 0.0, 0.0])
    for _ in range(4):
        w = np.minimum(1.0, 22 / np.maximum(np.abs(shift - design @ fit), 1e-5))
        lhs = (design.T * w) @ design + np.diag([0, 0.025, 0.025]) * w.sum()
        fit = np.linalg.solve(lhs, (design.T * w) @ shift)
    coeff[:3] = np.clip(fit * [0.88, 0.84, 0.84], -85, 85) / 255
    coeff[3:6] = np.clip(diff * 0.90, -68, 68) / 255 if chroma > 3 else 0
    coeff[-1] = saturation
    return coeff


def prepare(src, donor, inner, points, five, labels):
    """Non-differentiable fixed geometry, donor padding and lighting statistics."""
    if any(im.shape != (256, 256, 3) or im.dtype != np.uint8 for im in (src, donor)):
        raise ValueError("Expected 256x256 RGB uint8")
    if labels.shape != (2, 256, 256) or inner.shape != (256, 256) or not inner.any():
        raise ValueError("Invalid geometry or labels")
    span = float(np.linalg.norm(five[1] - five[0]))
    if not np.isfinite(span) or span < 2 or not np.isfinite(points).all():
        raise ValueError("Invalid landmarks")
    source, portrait = labels
    oval = inner >= 128
    visible = visible_face(source, oval)
    protected, dark = protected_lenses(src, source, visible, span)
    allowed = np.isin(portrait, FACE)
    skin = portrait == 1
    if not skin.any() or not visible.any():
        raise ValueError("Empty semantic support")
    # Feather inward only. Hair, opaque frames, clothing and the scene remain exact.
    mask = visible & ~protected
    core = features(points, span, source) & mask
    width = np.clip(0.092 * span, 5, 10)
    alpha = smooth((distance(mask) - 0.35) / width)
    alpha[core & (distance(~protected) > 1.5)] = 1
    alpha[~mask] = 0
    alpha = np.rint(alpha * 255).astype(np.uint8)

    # Extend reliable donor skin into contour gaps, independent of the source.
    inside = distance(allowed)
    margin = np.clip(0.15 * span, 7, 15)
    safe = skin & (inside > margin) & (distance(skin) > 3.5)
    if safe.sum() < 64:
        safe = skin
    pad = extend_skin(donor, safe)
    organ = np.isin(portrait, [2, 3, 4, 5, 10, 11, 12, 13])
    feature = cv2.GaussianBlur(organ.astype(np.float32), (0, 0), 2)
    mix = np.maximum(smooth((inside - 3) / margin), smooth(feature * 2) * smooth(inside / 3))
    mix = np.rint(255 * mix).astype(np.uint8)
    pigment = np.isin(portrait, [4, 5, 11, 12, 13])
    tint = np.rint(255 - 190 * cv2.GaussianBlur(pigment.astype(np.float32), (0, 0), 3))
    common = mask & (source == 1) & safe & ~core
    shift, n = skin_shift(src, donor, common)
    colour = illuminant(src, donor, common)
    fixed = dict(
        src=src,
        alpha=alpha,
        pad=pad,
        mix=mix,
        tint=tint.astype(np.uint8),
        shift=(shift / 255).astype(np.float32),
        colour=colour,
    )
    audit = dict(
        common=int(common.sum()),
        shift_pixels=n,
        dark_lenses=dark,
        colour=colour.tolist(),
        opaque=int((alpha == 255).sum()),
        protected=int(protected.sum()),
        core=int(core.sum()),
        donor_gap=int((~allowed & mask).sum()),
        beyond_oval=int(((alpha > 0) & ~oval).sum()),
        outside=int((alpha == 0).sum()),
        coverage=float(alpha[mask].mean() / 255),
        visible=int(visible.sum()),
    )
    return fixed, audit


def pixels(x):
    return x.permute(0, 3, 1, 2).float() / 255


def three_band(source, layer, alpha):
    """Undecimated Laplacian blend of the difference. No low band in the core."""
    delta = layer - source
    fine = F.avg_pool2d(delta, 3, stride=1, padding=1, count_include_pad=False)
    coarse = F.avg_pool2d(fine, 9, stride=1, padding=4, count_include_pad=False)
    mid = alpha.square() * (3 - 2 * alpha)
    high = mid.square() * (3 - 2 * mid)
    inside = source + alpha * coarse + mid * (fine - coarse) + high * (delta - fine)
    return torch.where(alpha == 1, layer, torch.where(alpha == 0, source, inside))


def compose(donor, fixed, variant):
    """BCHW linear operations in [0, 1] sRGB. No rounding on the learned path."""
    src = pixels(fixed["src"])
    mix = fixed["mix"][:, None].float() / 255
    alpha = fixed["alpha"][:, None].float() / 255
    face = donor.float() * mix + pixels(fixed["pad"]) * (1 - mix)
    if variant == "B1":
        layer = face + 4 * face * (1 - face) * fixed["shift"][:, :, None, None]
        return torch.lerp(src, layer, alpha).clamp(0, 1)
    if variant != "B2":
        raise ValueError("Unknown compositor")
    c = fixed["colour"][:, :, None, None].float()
    axis = (torch.arange(256, device=src.device, dtype=src.dtype) - 127.5) / 128
    plane = c[:, :1] + c[:, 1:2] * axis + c[:, 2:3] * axis[:, None]
    lum = (face * face.new_tensor(LUMA)[None, :, None, None]).sum(1, keepdim=True)
    # Reduce clipping in deep shadows and highlights, keep the colour of eyes and teeth.
    gain = (4 * lum * (1 - lum)).clamp(1e-5, 1).sqrt()
    lit = (lum + gain * plane.clamp(-0.4, 0.4)).clamp(0, 1)
    tint = fixed["tint"][:, None].float() / 255
    layer = lit + c[:, 6:] * (face - lum) + gain * c[:, 3:6] * tint
    return three_band(src, layer.clamp(0, 1), alpha).clamp(0, 1)


def quantize(img):
    if not torch.isfinite(img).all():
        raise ValueError("Nonfinite pixels")
    return (img.permute(0, 2, 3, 1) * 255).round().clamp(0, 255).byte().cpu().numpy()
