from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
from PIL import Image

from facial_recog.core.interfaces import Anonymizer, ImageLike
from facial_recog.core.registry import ANONYMIZERS
from facial_recog.datasets.transforms import as_rgb_array, clip_box


def _default_face_box(width: int, height: int) -> tuple[int, int, int, int]:
    """Deterministic fallback for smoke tests; formal experiments supply detected boxes."""
    return (
        int(round(width * 0.18)),
        int(round(height * 0.10)),
        int(round(width * 0.82)),
        int(round(height * 0.90)),
    )


def ellipse_mask(
    image_size: tuple[int, int],
    box: Sequence[float] | None = None,
    feather_radius: float = 5.0,
) -> np.ndarray:
    width, height = image_size
    x1, y1, x2, y2 = clip_box(box or _default_face_box(width, height), image_size)
    mask = np.zeros((height, width), dtype=np.uint8)
    center = ((x1 + x2) // 2, (y1 + y2) // 2)
    axes = (max(1, (x2 - x1) // 2), max(1, (y2 - y1) // 2))
    cv2.ellipse(mask, center, axes, 0, 0, 360, 255, thickness=-1)
    if feather_radius > 0:
        kernel = max(3, int(round(feather_radius * 4)) | 1)
        mask = cv2.GaussianBlur(mask, (kernel, kernel), feather_radius)
    return mask.astype(np.float32) / 255.0


def _normalized_mask(face_mask: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
    width, height = image_size
    mask = np.asarray(face_mask)
    if mask.ndim == 3 and mask.shape[2] == 1:
        mask = mask[..., 0]
    if mask.shape != (height, width):
        raise ValueError(
            f"Face mask shape {mask.shape} does not match image shape {(height, width)}"
        )
    normalized = mask.astype(np.float32)
    if normalized.size and float(normalized.max()) > 1.0:
        normalized /= 255.0
    return np.clip(normalized, 0.0, 1.0)


def _resolve_mask(
    image_size: tuple[int, int],
    face_mask: np.ndarray | None,
    face_box: tuple[int, int, int, int] | None,
    *,
    feather_radius: float,
    allow_fallback_ellipse: bool,
) -> np.ndarray:
    if face_mask is not None:
        return _normalized_mask(face_mask, image_size)
    if face_box is not None:
        return ellipse_mask(image_size, face_box, feather_radius)
    if not allow_fallback_ellipse:
        raise ValueError("An inner-face mask is required; fallback ellipse is disabled")
    return ellipse_mask(image_size, None, feather_radius)


def _composite(original: np.ndarray, changed: np.ndarray, mask: np.ndarray) -> Image.Image:
    alpha = mask[..., None]
    result = np.rint(changed * alpha + original * (1.0 - alpha))
    return Image.fromarray(np.clip(result, 0, 255).astype(np.uint8), mode="RGB")


@ANONYMIZERS.register("gaussian")
class GaussianAnonymizer(Anonymizer):
    def __init__(
        self,
        feather_radius: float = 5.0,
        allow_fallback_ellipse: bool = False,
    ) -> None:
        self.feather_radius = feather_radius
        self.allow_fallback_ellipse = allow_fallback_ellipse

    def anonymize(
        self,
        image: ImageLike,
        *,
        strength: float,
        face_mask: np.ndarray | None = None,
        face_box: tuple[int, int, int, int] | None = None,
    ) -> Image.Image:
        if strength <= 0:
            raise ValueError("Gaussian sigma must be positive")
        original = as_rgb_array(image)
        height, width = original.shape[:2]
        changed = cv2.GaussianBlur(original, (0, 0), sigmaX=strength, sigmaY=strength)
        mask = _resolve_mask(
            (width, height),
            face_mask,
            face_box,
            feather_radius=self.feather_radius,
            allow_fallback_ellipse=self.allow_fallback_ellipse,
        )
        return _composite(original, changed, mask)


@ANONYMIZERS.register("mosaic")
class MosaicAnonymizer(Anonymizer):
    def __init__(
        self,
        feather_radius: float = 5.0,
        allow_fallback_ellipse: bool = False,
    ) -> None:
        self.feather_radius = feather_radius
        self.allow_fallback_ellipse = allow_fallback_ellipse

    def anonymize(
        self,
        image: ImageLike,
        *,
        strength: float,
        face_mask: np.ndarray | None = None,
        face_box: tuple[int, int, int, int] | None = None,
    ) -> Image.Image:
        block_size = int(round(strength))
        if block_size < 2:
            raise ValueError("Mosaic block size must be at least two pixels")
        original = as_rgb_array(image)
        height, width = original.shape[:2]
        mask = _resolve_mask(
            (width, height),
            face_mask,
            face_box,
            feather_radius=self.feather_radius,
            allow_fallback_ellipse=self.allow_fallback_ellipse,
        )
        nonzero_y, nonzero_x = np.nonzero(mask > 0)
        if not len(nonzero_x):
            raise ValueError("Face mask is empty")
        x1, y1 = int(nonzero_x.min()), int(nonzero_y.min())
        x2, y2 = int(nonzero_x.max()) + 1, int(nonzero_y.max()) + 1
        region = original[y1:y2, x1:x2]
        small_width = max(1, round((x2 - x1) / block_size))
        small_height = max(1, round((y2 - y1) / block_size))
        small = cv2.resize(region, (small_width, small_height), interpolation=cv2.INTER_AREA)
        pixelated = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
        changed = original.copy()
        changed[y1:y2, x1:x2] = pixelated
        return _composite(original, changed, mask)
