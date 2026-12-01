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


def _composite(original: np.ndarray, changed: np.ndarray, mask: np.ndarray) -> Image.Image:
    alpha = mask[..., None]
    result = np.rint(changed * alpha + original * (1.0 - alpha))
    return Image.fromarray(np.clip(result, 0, 255).astype(np.uint8), mode="RGB")


@ANONYMIZERS.register("gaussian")
class GaussianAnonymizer(Anonymizer):
    def __init__(self, feather_radius: float = 5.0) -> None:
        self.feather_radius = feather_radius

    def anonymize(
        self,
        image: ImageLike,
        *,
        strength: float,
        face_box: tuple[int, int, int, int] | None = None,
    ) -> Image.Image:
        if strength <= 0:
            raise ValueError("Gaussian sigma must be positive")
        original = as_rgb_array(image)
        height, width = original.shape[:2]
        changed = cv2.GaussianBlur(original, (0, 0), sigmaX=strength, sigmaY=strength)
        mask = ellipse_mask((width, height), face_box, self.feather_radius)
        return _composite(original, changed, mask)


@ANONYMIZERS.register("mosaic")
class MosaicAnonymizer(Anonymizer):
    def __init__(self, feather_radius: float = 5.0) -> None:
        self.feather_radius = feather_radius

    def anonymize(
        self,
        image: ImageLike,
        *,
        strength: float,
        face_box: tuple[int, int, int, int] | None = None,
    ) -> Image.Image:
        block_size = int(round(strength))
        if block_size < 2:
            raise ValueError("Mosaic block size must be at least two pixels")
        original = as_rgb_array(image)
        height, width = original.shape[:2]
        x1, y1, x2, y2 = clip_box(
            face_box or _default_face_box(width, height), (width, height)
        )
        region = original[y1:y2, x1:x2]
        small_width = max(1, round((x2 - x1) / block_size))
        small_height = max(1, round((y2 - y1) / block_size))
        small = cv2.resize(region, (small_width, small_height), interpolation=cv2.INTER_AREA)
        pixelated = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
        changed = original.copy()
        changed[y1:y2, x1:x2] = pixelated
        mask = ellipse_mask((width, height), (x1, y1, x2, y2), self.feather_radius)
        return _composite(original, changed, mask)
