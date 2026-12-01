from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

Box = tuple[int, int, int, int]
CANONICAL_FIVE_POINTS_112 = np.asarray(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def as_rgb_array(image: Image.Image | np.ndarray) -> np.ndarray:
    """Convert PIL/NumPy input to contiguous uint8 HWC RGB."""
    if isinstance(image, Image.Image):
        array = np.asarray(image.convert("RGB"), dtype=np.uint8)
    else:
        array = np.asarray(image)
        if array.ndim == 2:
            array = np.repeat(array[..., None], 3, axis=2)
        if array.ndim != 3 or array.shape[2] not in (3, 4):
            raise ValueError(f"Expected HxW, HxWx3 or HxWx4 image; got {array.shape}")
        array = np.clip(array[..., :3], 0, 255).astype(np.uint8)
    return np.ascontiguousarray(array)


def resize_rgb(image: Image.Image | np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize RGB using antialiased bicubic sampling. Size is (height, width)."""
    rgb = as_rgb_array(image)
    height, width = size
    return cv2.resize(rgb, (width, height), interpolation=cv2.INTER_CUBIC)


def clip_box(box: Sequence[float], image_size: tuple[int, int]) -> Box:
    """Clip an xyxy box to a (width, height) canvas and reject empty results."""
    if len(box) != 4:
        raise ValueError("A face box must contain x1, y1, x2, y2")
    width, height = image_size
    x1, y1, x2, y2 = [int(round(float(value))) for value in box]
    x1, x2 = max(0, x1), min(width, x2)
    y1, y2 = max(0, y1), min(height, y2)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Empty face box after clipping: {(x1, y1, x2, y2)}")
    return x1, y1, x2, y2


def expand_box(box: Sequence[float], image_size: tuple[int, int], ratio: float = 0.08) -> Box:
    if ratio < 0:
        raise ValueError("Expansion ratio must be non-negative")
    x1, y1, x2, y2 = [float(value) for value in box]
    delta_x = (x2 - x1) * ratio
    delta_y = (y2 - y1) * ratio
    return clip_box((x1 - delta_x, y1 - delta_y, x2 + delta_x, y2 + delta_y), image_size)


def box_from_landmarks(
    landmarks: np.ndarray,
    image_size: tuple[int, int],
    expand_ratio: float = 0.08,
) -> Box:
    points = np.asarray(landmarks, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3:
        raise ValueError("Landmarks must have shape [N, 2] with N >= 3")
    raw = (points[:, 0].min(), points[:, 1].min(), points[:, 0].max(), points[:, 1].max())
    return expand_box(raw, image_size, expand_ratio)


def locked_face_crops(
    original: Image.Image | np.ndarray,
    anonymized: Image.Image | np.ndarray,
    box: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Apply one box detected from the original to both paired final images."""
    original_rgb = as_rgb_array(original)
    anonymized_rgb = as_rgb_array(anonymized)
    if original_rgb.shape[:2] != anonymized_rgb.shape[:2]:
        raise ValueError("Original and anonymized images must have identical canvas sizes")
    height, width = original_rgb.shape[:2]
    x1, y1, x2, y2 = clip_box(box, (width, height))
    return original_rgb[y1:y2, x1:x2].copy(), anonymized_rgb[y1:y2, x1:x2].copy()


def clahe_gray(
    image: Image.Image | np.ndarray,
    *,
    size: tuple[int, int] = (48, 48),
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Canonical FER grayscale + CLAHE transform used in train and joint evaluation."""
    rgb = as_rgb_array(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    normalized = clahe.apply(gray)
    height, width = size
    return cv2.resize(normalized, (width, height), interpolation=cv2.INTER_CUBIC)


def align_five_points(
    image: Image.Image | np.ndarray,
    landmarks: np.ndarray,
    output_size: int = 112,
) -> np.ndarray:
    """Similarity-align five points in left-eye/right-eye/nose/mouth order."""
    source = np.asarray(landmarks, dtype=np.float32)
    if source.shape != (5, 2):
        raise ValueError(f"Expected five landmarks with shape (5, 2); got {source.shape}")
    destination = CANONICAL_FIVE_POINTS_112 * (output_size / 112.0)
    matrix, _ = cv2.estimateAffinePartial2D(source, destination, method=cv2.LMEDS)
    if matrix is None:
        raise ValueError("Could not estimate a five-point similarity transform")
    return cv2.warpAffine(
        as_rgb_array(image),
        matrix,
        (output_size, output_size),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )


def save_png(image: Image.Image | np.ndarray, path: str | Path, compress_level: int = 3) -> None:
    """Persist the final RGB image as lossless PNG."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(as_rgb_array(image), mode="RGB").save(
        destination,
        format="PNG",
        compress_level=int(compress_level),
    )
