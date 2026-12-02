from pathlib import Path

import numpy as np

from facial_recog.preprocessing.face_geometry import (
    FACE_OVAL,
    geometry_from_landmarks,
    load_geometry,
    save_geometry,
)


def _synthetic_landmarks() -> np.ndarray:
    angles = np.linspace(0, 2 * np.pi, 478, endpoint=False)
    points = np.zeros((478, 3), dtype=np.float32)
    points[:, 0] = 0.5 + 0.25 * np.cos(angles)
    points[:, 1] = 0.5 + 0.35 * np.sin(angles)
    points[np.asarray(FACE_OVAL), 0] = 0.5 + 0.30 * np.cos(
        np.linspace(-np.pi / 2, 3 * np.pi / 2, len(FACE_OVAL), endpoint=False)
    )
    points[np.asarray(FACE_OVAL), 1] = 0.5 + 0.42 * np.sin(
        np.linspace(-np.pi / 2, 3 * np.pi / 2, len(FACE_OVAL), endpoint=False)
    )
    return points


def test_geometry_artifact_roundtrip(tmp_path: Path) -> None:
    geometry = geometry_from_landmarks(_synthetic_landmarks(), (320, 240))
    assert geometry.landmarks.shape == (478, 3)
    assert geometry.five_points.shape == (5, 2)
    assert geometry.expression_contour.shape == (256, 256)
    assert geometry.inner_face_mask.shape == (256, 256)
    assert geometry.expression_contour.max() == 255
    assert geometry.inner_face_mask.max() == 255
    assert np.count_nonzero(geometry.inner_face_mask) > 1000

    path = tmp_path / "geometry.npz"
    save_geometry(geometry, path)
    restored = load_geometry(path)
    np.testing.assert_allclose(restored.five_points, geometry.five_points)
    np.testing.assert_array_equal(restored.face_box, geometry.face_box)
    np.testing.assert_array_equal(restored.inner_face_mask, geometry.inner_face_mask)
