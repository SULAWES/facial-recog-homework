import cv2
import numpy as np
from PIL import Image

from facial_recog.datasets.transforms import (
    clahe_gray,
    locked_face_crops,
    resize_gray_antialiased,
    resize_rgb,
    save_png,
)


def test_locked_crop_applies_exact_same_box() -> None:
    image = np.arange(20 * 30 * 3, dtype=np.uint8).reshape(20, 30, 3)
    original, anonymized = locked_face_crops(image, image.copy(), (3, 4, 18, 16))
    assert original.shape == (12, 15, 3)
    np.testing.assert_array_equal(original, anonymized)


def test_clahe_contract_is_grayscale_48() -> None:
    image = np.tile(np.arange(64, dtype=np.uint8), (64, 1))
    transformed = clahe_gray(Image.fromarray(image))
    assert transformed.shape == (48, 48)
    assert transformed.dtype == np.uint8


def test_clahe_runs_after_resize_in_the_canonical_domain() -> None:
    y, x = np.mgrid[:79, :113]
    gray = ((x * 5 + y * 3 + (x // 7) * 19) % 256).astype(np.uint8)
    image = Image.fromarray(gray)
    transformed = clahe_gray(image)
    resized = resize_gray_antialiased(gray, (48, 48))
    expected = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(resized)
    np.testing.assert_array_equal(transformed, expected)

    legacy = resize_gray_antialiased(
        cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray),
        (48, 48),
    )
    assert float(np.abs(transformed.astype(float) - legacy).mean()) > 1.0


def test_antialiased_resize_suppresses_checkerboard_aliasing() -> None:
    y, x = np.mgrid[:63, :67]
    checkerboard = ((x + y) % 2 * 255).astype(np.uint8)
    resized = resize_gray_antialiased(checkerboard, (13, 11))
    assert resized.shape == (13, 11)
    assert float(resized.std()) < 3.0
    rgb = np.repeat(checkerboard[..., None], 3, axis=2)
    assert resize_rgb(rgb, (13, 11)).shape == (13, 11, 3)


def test_final_storage_is_lossless_png(tmp_path) -> None:
    image = np.random.default_rng(4).integers(0, 256, (17, 23, 3), dtype=np.uint8)
    path = tmp_path / "final.png"
    save_png(image, path)
    with Image.open(path) as loaded:
        assert loaded.format == "PNG"
        np.testing.assert_array_equal(np.asarray(loaded.convert("RGB")), image)
