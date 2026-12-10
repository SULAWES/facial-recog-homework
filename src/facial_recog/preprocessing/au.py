# LibreFace-derived alignment; USC copyright/license: third_party/LibreFace_LICENSE.rst.
from __future__ import annotations

import numpy as np

# LibreFace's MediaPipe eye/lip groups, in the official extraction order.
LEFT_EYE = (263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398)
RIGHT_EYE = (33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173)
LIPS = (
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0,
    267, 269, 270, 409, 78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308,
    191, 80, 81, 82, 13, 312, 311, 310, 415,
)


def libreface_alignment_quad(landmarks: np.ndarray) -> np.ndarray:
    """Return TL, BL, BR, TR crop corners from original canvas-pixel landmarks.

    Geometry follows ihp-lab/LibreFace b98b2598's image_align. Sampling is
    implemented separately in Torch so generated pixels retain their gradients.
    """
    points = np.asarray(landmarks, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] < 468 or points.shape[1] < 2:
        raise ValueError("AU alignment requires at least 468 xy landmarks")
    selected = points[np.asarray(LEFT_EYE + RIGHT_EYE + LIPS), :2]
    if not np.isfinite(selected).all():
        raise ValueError("AU alignment landmarks must be finite")
    eye_right = selected[:16].mean(axis=0)
    eye_left = selected[16:32].mean(axis=0)
    mouth = selected[32:]
    mouth_center = (mouth[mouth[:, 0].argmin()] + mouth[mouth[:, 0].argmax()]) / 2
    eye_center = (eye_left + eye_right) / 2
    eye_to_eye = eye_right - eye_left
    eye_to_mouth = mouth_center - eye_center
    x = eye_to_eye - np.flip(eye_to_mouth) * (-1, 1)
    length = np.linalg.norm(x)
    scale = max(np.linalg.norm(eye_to_eye) * 2.0, np.linalg.norm(eye_to_mouth) * 1.8)
    if length < 1e-6 or scale < 1e-6:
        raise ValueError("Degenerate landmarks cannot define AU alignment")
    x = x / length * scale
    y = np.flip(x) * (-1, 1)
    center = eye_center + eye_to_mouth * 0.1
    return np.stack((center - x - y, center - x + y, center + x + y, center + x - y)).astype(
        np.float32
    )


def flip_alignment_quad(quad: np.ndarray, canvas_width: int) -> np.ndarray:
    """Mirror source and aligned output together, preserving upright crop order."""
    flipped = np.asarray(quad, dtype=np.float32).copy()
    flipped[:, 0] = canvas_width - 1 - flipped[:, 0]
    return flipped[[3, 2, 1, 0]].copy()
