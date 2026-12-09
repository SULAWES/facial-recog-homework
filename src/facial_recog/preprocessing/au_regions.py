from __future__ import annotations

import cv2
import numpy as np

from facial_recog.preprocessing.face_geometry import (
    EXPRESSION_CONTOURS,
    FaceGeometry,
    source_to_canvas_points,
)

AU_REGION_VERSION = "landmark_hulls_interocular_soft_v1"
AU_REGION_NAMES = ("brow_eye", "nose_cheek", "mouth")
# AU6 contributes to both the eye and cheek regions. This is a coarse spatial prior,
# not an assertion that these regions isolate facial muscles or identity information.
AU_REGION_UNITS = ((1, 2, 4, 5, 6), (6, 9), (12, 15, 17, 20, 25, 26))


def au_region_maps(geometry: FaceGeometry) -> np.ndarray:
    """Three soft, overlap-bounded maps on the existing geometry canvas, without RGB."""
    points = source_to_canvas_points(geometry.landmarks, geometry)[:, :2]
    if points.ndim != 2 or len(points) < 468 or not np.isfinite(points).all():
        raise ValueError("AU regions require finite cached MediaPipe landmarks")
    width, height = (int(v) for v in geometry.canvas_size)
    inner = (geometry.inner_face_mask > 0).astype(np.float32)
    if inner.shape != (height, width) or not inner.any():
        raise ValueError("AU regions require a nonempty geometry canvas inner-face mask")
    eyes = source_to_canvas_points(geometry.five_points, geometry)[:2, :2]
    distance = float(np.linalg.norm(eyes[1] - eyes[0]))
    if not np.isfinite(distance) or distance < 1:
        raise ValueError("AU regions require distinct cached eye centers")
    radius = max(1, int(round(distance * 0.08)))
    sigma = max(1.0, distance * 0.035)
    kernel = 2 * int(np.ceil(3 * sigma)) + 1
    dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)

    def hull(lines: tuple[int, ...], extra: tuple[int, ...] = ()) -> np.ndarray:
        indices = [index for line in lines for index in EXPRESSION_CONTOURS[line]]
        indices.extend(extra)
        polygon = cv2.convexHull(np.rint(points[indices]).astype(np.int32))
        raster = np.zeros((height, width), np.uint8)
        cv2.fillConvexPoly(raster, polygon, 255, lineType=cv2.LINE_AA)
        return raster

    eyes_mask = np.maximum(hull((0, 1, 4, 5)), hull((2, 3, 6, 7)))
    # The band from lower eyelids through the upper lip contains the nose and cheeks.
    rasters = (eyes_mask, hull((5, 7, 8), (1,)), hull((8, 9, 10, 11)))
    maps = np.stack(
        [
            cv2.GaussianBlur(
                cv2.dilate(raster, dilate).astype(np.float32) / 255.0,
                (kernel, kernel),
                sigma,
                borderType=cv2.BORDER_CONSTANT,
            )
            * inner
            for raster in rasters
        ]
    )
    maps /= np.maximum(maps.sum(axis=0, keepdims=True), 1.0)
    # Profile faces can place a projected feature outside the existing inner-face
    # mask. Leave each region zero, including when all three have no intersection;
    # do not invent a fallback or enlarge the edit mask. The source inner-face mask
    # must still be nonempty, as checked above.
    if not np.isfinite(maps).all():
        raise ValueError("Cached geometry produced nonfinite AU regions")
    return maps.astype(np.float32)
