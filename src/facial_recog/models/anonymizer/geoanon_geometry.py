"""Face-Adapter coordinates and GeoAnon composition. All affine matrices map pixel xy."""

from __future__ import annotations

import cv2
import numpy as np


def warp(image, matrix, size, *, binary=False):
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (2, 3) or not np.isfinite(matrix).all():
        raise ValueError("Invalid affine transform")
    scale = np.linalg.svd(matrix[:, :2], compute_uv=False).min()
    if scale < 1e-5:
        raise ValueError("Degenerate affine transform")
    if scale < 1 and not binary:
        sigma = 0.5 * np.sqrt(1 / scale**2 - 1)
        if sigma > 0.1:
            image = cv2.GaussianBlur(image, (0, 0), sigma)
    return cv2.warpAffine(
        image, matrix, (size, size), flags=cv2.INTER_NEAREST if binary else cv2.INTER_LINEAR
    )


def affine_chain(first, second):
    return (np.vstack([second, [0, 0, 1]]) @ np.vstack([first, [0, 0, 1]]))[:2]


def hull(points, size):
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Invalid projected points")
    polygon = cv2.convexHull(np.rint(points).astype(np.int32))
    if cv2.contourArea(polygon) < 1:
        raise ValueError("Degenerate projected face")
    return cv2.fillConvexPoly(np.zeros((size, size), np.uint8), polygon, 1)


def expand(mask, radius):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    return cv2.dilate(mask.astype(np.uint8), kernel)


def replacement_masks(inner, projection, parsing, protected, dilation, feather):
    # BiSeNet's 19 classes. Restore occluders only outside the source eye/mouth regions.
    skin = np.isin(parsing, [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13])
    core = expand((inner > 0) | (projection > 0) | skin | (protected > 0), dilation)
    visible = ~(np.isin(parsing, [6, 9, 15, 16, 17, 18]) & (protected == 0))
    # ControlNet never sees original eye/mouth or other raw face pixels, even under glasses.
    distance = cv2.distanceTransform(1 - core, cv2.DIST_L2, 5)
    alpha = np.clip(1 - distance / feather, 0, 1) * visible
    return core.astype(bool), alpha.astype(np.float32)


def composite(canvas, generated, alpha, crop_to_canvas):
    # Resample premultiplied colors. The background remains exact wherever coverage is zero.
    color = warp(generated.astype(np.float32) * alpha[..., None], crop_to_canvas, 256)
    coverage = warp(alpha, crop_to_canvas, 256).clip(0, 1)
    return np.rint(color + canvas * (1 - coverage[..., None])).clip(0, 255).astype(np.uint8)
