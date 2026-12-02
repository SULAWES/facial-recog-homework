from pathlib import Path

import numpy as np

from facial_recog.preprocessing.face_geometry import (
    FACE_OVAL,
    GEOMETRY_SCHEMA_VERSION,
    canvas_raster_to_source,
    canvas_to_source_points,
    geometry_from_landmarks,
    load_geometry,
    save_geometry,
    source_image_to_canvas,
    source_to_canvas_box,
    source_to_canvas_points,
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
    np.testing.assert_array_equal(geometry.source_size, [320, 240])
    np.testing.assert_array_equal(geometry.canvas_size, [256, 256])
    assert geometry.expression_contour.max() == 255
    assert geometry.inner_face_mask.max() == 255
    assert np.count_nonzero(geometry.inner_face_mask) > 1000

    path = tmp_path / "geometry.npz"
    save_geometry(geometry, path)
    restored = load_geometry(path)
    np.testing.assert_allclose(restored.five_points, geometry.five_points)
    np.testing.assert_array_equal(restored.face_box, geometry.face_box)
    np.testing.assert_array_equal(restored.inner_face_mask, geometry.inner_face_mask)
    np.testing.assert_array_equal(restored.canvas_size, geometry.canvas_size)
    with np.load(path, allow_pickle=False) as archive:
        assert int(archive["schema_version"]) == GEOMETRY_SCHEMA_VERSION
        assert str(archive["source_geometry_coordinate_space"]) == "source_pixel_xy"
        assert str(archive["raster_coordinate_space"]) == "canvas_pixel_yx"


def test_geometry_converts_non_square_source_and_canvas_coordinates() -> None:
    geometry = geometry_from_landmarks(
        _synthetic_landmarks(),
        (550, 668),
        canvas_size=(320, 192),
    )
    source_points = np.asarray([[55.0, 66.8], [275.0, 334.0]], dtype=np.float32)
    canvas_points = source_to_canvas_points(source_points, geometry)
    np.testing.assert_allclose(canvas_points, [[32.0, 19.2], [160.0, 96.0]])
    np.testing.assert_allclose(canvas_to_source_points(canvas_points, geometry), source_points)
    source_mask = canvas_raster_to_source(geometry.inner_face_mask, geometry)
    assert source_mask.shape == (668, 550)


def test_source_image_and_box_share_the_geometry_canvas_transform() -> None:
    geometry = geometry_from_landmarks(
        _synthetic_landmarks(),
        (320, 180),
        canvas_size=(256, 256),
    )
    image = np.zeros((180, 320, 3), dtype=np.uint8)
    assert source_image_to_canvas(image, geometry).shape == (256, 256, 3)
    box = np.asarray([32.0, 18.0, 288.0, 162.0], dtype=np.float32)
    np.testing.assert_allclose(
        source_to_canvas_box(box, geometry),
        [25.6, 25.6, 230.4, 230.4],
        rtol=1e-5,
    )


def test_schema_v1_geometry_remains_loadable(tmp_path: Path) -> None:
    geometry = geometry_from_landmarks(_synthetic_landmarks(), (320, 240))
    path = tmp_path / "legacy.npz"
    np.savez_compressed(
        path,
        schema_version=np.asarray(1, dtype=np.int16),
        landmarks=geometry.landmarks,
        five_points=geometry.five_points,
        face_box=geometry.face_box,
        expression_contour=geometry.expression_contour,
        inner_face_mask=geometry.inner_face_mask,
        source_size=geometry.source_size,
    )
    restored = load_geometry(path)
    np.testing.assert_array_equal(restored.canvas_size, [256, 256])
