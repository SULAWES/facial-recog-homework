from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from facial_recog.datasets.transforms import (
    as_rgb_array,
    box_from_landmarks,
    resize_gray_antialiased,
    resize_rgb,
)

# Ordered MediaPipe indices. The face oval is used only for the inner-face mask;
# it is deliberately excluded from the expression-condition canvas.
FACE_OVAL = (
    10,
    338,
    297,
    332,
    284,
    251,
    389,
    356,
    454,
    323,
    361,
    288,
    397,
    365,
    379,
    378,
    400,
    377,
    152,
    148,
    176,
    149,
    150,
    136,
    172,
    58,
    132,
    93,
    234,
    127,
    162,
    21,
    54,
    103,
    67,
    109,
)

BROW_CONTOURS = (
    (70, 63, 105, 66, 107),
    (46, 53, 52, 65, 55),
    (336, 296, 334, 293, 300),
    (285, 295, 282, 283, 276),
)
EYE_CONTOURS = (
    (33, 246, 161, 160, 159, 158, 157, 173, 133),
    (33, 7, 163, 144, 145, 153, 154, 155, 133),
    (362, 398, 384, 385, 386, 387, 388, 466, 263),
    (362, 382, 381, 380, 374, 373, 390, 249, 263),
)
MOUTH_CONTOURS = (
    (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291),
    (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291),
    (78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308),
    (78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308),
)

EXPRESSION_CONTOURS = BROW_CONTOURS + EYE_CONTOURS + MOUTH_CONTOURS

# Image-left eye, image-right eye, nose, image-left mouth, image-right mouth.
FIVE_POINT_GROUPS = ((33, 133), (362, 263), (1,), (61,), (291,))

GEOMETRY_SCHEMA_VERSION = 2
SOURCE_GEOMETRY_COORDINATE_SPACE = "source_pixel_xy"
RASTER_COORDINATE_SPACE = "canvas_pixel_yx"


@dataclass(frozen=True)
class FaceGeometry:
    landmarks: np.ndarray
    five_points: np.ndarray
    face_box: np.ndarray
    expression_contour: np.ndarray
    inner_face_mask: np.ndarray
    source_size: np.ndarray
    canvas_size: np.ndarray


def scale_points_between_canvases(
    points: np.ndarray,
    from_size: tuple[int, int] | np.ndarray,
    to_size: tuple[int, int] | np.ndarray,
) -> np.ndarray:
    """Scale xy points between width/height canvases without changing other channels."""
    array = np.asarray(points, dtype=np.float32)
    if array.ndim < 1 or array.shape[-1] < 2:
        raise ValueError(f"Points must end in at least two xy coordinates; got {array.shape}")
    source = np.asarray(from_size, dtype=np.float32)
    target = np.asarray(to_size, dtype=np.float32)
    if source.shape != (2,) or target.shape != (2,):
        raise ValueError("Canvas sizes must be (width, height)")
    if np.any(source <= 0) or np.any(target <= 0):
        raise ValueError("Canvas dimensions must be positive")
    scaled = array.copy()
    scaled[..., :2] *= target / source
    return scaled


def organ_condition(geometry: FaceGeometry, size: tuple[int, int]) -> np.ndarray:
    """Render CHW brow, eye and mouth lines directly from source-pixel landmarks."""
    width, height = size
    points = scale_points_between_canvases(geometry.landmarks[:, :2], geometry.source_size, size)
    # OpenCV's AA rasterizer uses uint8 intensities and fixed-point subpixel vertices.
    vertices = np.rint(points * 256).astype(np.int32)
    channels = np.zeros((3, height, width), dtype=np.uint8)
    for channel, lines in zip(channels, (BROW_CONTOURS, EYE_CONTOURS, MOUTH_CONTOURS), strict=True):
        cv2.polylines(channel, [vertices[list(line)] for line in lines], False, 255,
                      thickness=1, lineType=cv2.LINE_AA, shift=8)
    return channels.astype(np.float32) / 255.0


def source_to_canvas_points(points: np.ndarray, geometry: FaceGeometry) -> np.ndarray:
    """Convert source-image xy coordinates to the cached raster canvas."""
    return scale_points_between_canvases(points, geometry.source_size, geometry.canvas_size)


def source_to_canvas_box(box: np.ndarray, geometry: FaceGeometry) -> np.ndarray:
    """Convert an xyxy source box by scaling both corners to the cached canvas."""
    array = np.asarray(box, dtype=np.float32)
    if array.shape != (4,):
        raise ValueError(f"A source face box must have shape (4,); got {array.shape}")
    return source_to_canvas_points(array.reshape(2, 2), geometry).reshape(4)


def source_image_to_canvas(image: Any, geometry: FaceGeometry) -> np.ndarray:
    """Resize a source image to the exact geometry canvas with antialiased bicubic sampling."""
    rgb = as_rgb_array(image)
    source_width, source_height = (int(value) for value in geometry.source_size)
    if (rgb.shape[1], rgb.shape[0]) != (source_width, source_height):
        raise ValueError(
            f"Image size {(rgb.shape[1], rgb.shape[0])} does not match geometry "
            f"source size {(source_width, source_height)}"
        )
    canvas_width, canvas_height = (int(value) for value in geometry.canvas_size)
    return resize_rgb(rgb, (canvas_height, canvas_width))


def canvas_to_source_points(points: np.ndarray, geometry: FaceGeometry) -> np.ndarray:
    """Convert cached raster-canvas xy coordinates to source-image coordinates."""
    return scale_points_between_canvases(points, geometry.canvas_size, geometry.source_size)


def canvas_raster_to_source(raster: np.ndarray, geometry: FaceGeometry) -> np.ndarray:
    """Resize a cached canvas raster to the source image while retaining soft mask edges."""
    array = np.asarray(raster)
    if array.ndim not in (2, 3):
        raise ValueError(f"Raster must have shape HxW or HxWxC; got {array.shape}")
    canvas_width, canvas_height = (int(value) for value in geometry.canvas_size)
    if array.shape[:2] != (canvas_height, canvas_width):
        raise ValueError(
            f"Raster shape {array.shape[:2]} does not match canvas "
            f"{(canvas_height, canvas_width)}"
        )
    source_width, source_height = (int(value) for value in geometry.source_size)
    if array.ndim == 2:
        return resize_gray_antialiased(array, (source_height, source_width))
    return cv2.resize(array, (source_width, source_height), interpolation=cv2.INTER_LINEAR)


def _scale_landmarks(landmarks: np.ndarray, image_size: tuple[int, int]) -> np.ndarray:
    points = np.asarray(landmarks, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] not in (2, 3) or len(points) < 468:
        raise ValueError(f"Expected at least 468 MediaPipe landmarks; got {points.shape}")
    width, height = image_size
    scaled = points.copy()
    # MediaPipe emits normalized x/y/z. Permit already-pixel coordinates for tests/imports.
    if float(np.nanmax(np.abs(points[:, :2]))) <= 2.0:
        scaled[:, 0] *= width
        scaled[:, 1] *= height
        if scaled.shape[1] == 3:
            scaled[:, 2] *= width
    return scaled


def _five_points(landmarks: np.ndarray) -> np.ndarray:
    return np.stack(
        [landmarks[np.asarray(group), :2].mean(axis=0) for group in FIVE_POINT_GROUPS]
    ).astype(np.float32)


def geometry_from_landmarks(
    landmarks: np.ndarray,
    image_size: tuple[int, int],
    *,
    canvas_size: tuple[int, int] = (256, 256),
    box_expand_ratio: float = 0.08,
) -> FaceGeometry:
    """Build shared geometry; image_size and canvas_size are both (width, height)."""
    width, height = image_size
    scaled = _scale_landmarks(landmarks, image_size)
    expression_indices = np.unique(
        np.concatenate([np.asarray(line) for line in EXPRESSION_CONTOURS])
    )
    face_box = np.asarray(
        box_from_landmarks(scaled[expression_indices, :2], image_size, box_expand_ratio),
        dtype=np.int32,
    )

    canvas_width, canvas_height = canvas_size
    canvas_size_array = np.asarray([canvas_width, canvas_height], dtype=np.int32)
    canvas_points = np.rint(
        scale_points_between_canvases(
            scaled[:, :2],
            np.asarray([width, height]),
            canvas_size_array,
        )
    ).astype(np.int32)
    contour = np.zeros((canvas_height, canvas_width), dtype=np.uint8)
    for line in EXPRESSION_CONTOURS:
        cv2.polylines(
            contour,
            [canvas_points[np.asarray(line)]],
            isClosed=False,
            color=255,
            thickness=2,
            lineType=cv2.LINE_AA,
        )

    mask = np.zeros_like(contour)
    oval = canvas_points[np.asarray(FACE_OVAL)]
    cv2.fillPoly(mask, [oval], color=255, lineType=cv2.LINE_AA)
    return FaceGeometry(
        landmarks=scaled.astype(np.float32),
        five_points=_five_points(scaled),
        face_box=face_box,
        expression_contour=contour,
        inner_face_mask=mask,
        source_size=np.asarray([width, height], dtype=np.int32),
        canvas_size=canvas_size_array,
    )


def save_geometry(geometry: FaceGeometry, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination,
        schema_version=np.asarray(GEOMETRY_SCHEMA_VERSION, dtype=np.int16),
        source_geometry_coordinate_space=np.asarray(SOURCE_GEOMETRY_COORDINATE_SPACE),
        raster_coordinate_space=np.asarray(RASTER_COORDINATE_SPACE),
        landmarks=geometry.landmarks,
        five_points=geometry.five_points,
        face_box=geometry.face_box,
        expression_contour=geometry.expression_contour,
        inner_face_mask=geometry.inner_face_mask,
        source_size=geometry.source_size,
        canvas_size=geometry.canvas_size,
    )


def load_geometry(path: str | Path) -> FaceGeometry:
    with np.load(path, allow_pickle=False) as archive:
        schema_version = int(archive["schema_version"])
        if schema_version not in (1, GEOMETRY_SCHEMA_VERSION):
            raise ValueError(f"Unsupported face-geometry schema in {path}")
        if schema_version == GEOMETRY_SCHEMA_VERSION:
            source_space = str(archive["source_geometry_coordinate_space"])
            raster_space = str(archive["raster_coordinate_space"])
            if source_space != SOURCE_GEOMETRY_COORDINATE_SPACE:
                raise ValueError(f"Unsupported source coordinate space in {path}: {source_space}")
            if raster_space != RASTER_COORDINATE_SPACE:
                raise ValueError(f"Unsupported raster coordinate space in {path}: {raster_space}")
            canvas_size = archive["canvas_size"]
        else:
            mask_height, mask_width = archive["inner_face_mask"].shape[:2]
            canvas_size = np.asarray([mask_width, mask_height], dtype=np.int32)
        return FaceGeometry(
            landmarks=archive["landmarks"],
            five_points=archive["five_points"],
            face_box=archive["face_box"],
            expression_contour=archive["expression_contour"],
            inner_face_mask=archive["inner_face_mask"],
            source_size=archive["source_size"],
            canvas_size=canvas_size,
        )


class MediaPipeFaceLandmarker:
    """Lazy MediaPipe Tasks adapter, keeping the dependency optional."""

    def __init__(
        self,
        model_asset: str | Path,
        *,
        min_face_detection_confidence: float = 0.5,
        min_face_presence_confidence: float = 0.5,
    ) -> None:
        try:
            import mediapipe as mp
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
        except ImportError as exc:
            raise RuntimeError(
                "MediaPipe is optional; install the project with the 'geometry' extra"
            ) from exc
        asset = Path(model_asset)
        if not asset.is_file():
            raise FileNotFoundError(f"MediaPipe face landmarker model not found: {asset}")
        options = vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(asset)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=min_face_detection_confidence,
            min_face_presence_confidence=min_face_presence_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._mp: Any = mp
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def detect(self, image: np.ndarray) -> np.ndarray | None:
        rgb = as_rgb_array(image)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect(mp_image)
        if not result.face_landmarks:
            return None
        return np.asarray(
            [[point.x, point.y, point.z] for point in result.face_landmarks[0]],
            dtype=np.float32,
        )

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> MediaPipeFaceLandmarker:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
