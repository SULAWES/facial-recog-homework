import numpy as np
import pytest

from scripts.portrait_val.anon.boundary import contrast, crossing, summarize
from scripts.portrait_val.motion_metrics import Paired


def test_midline_4_neighbours_no_wrap():
    a = np.array([[0, 0, 0, 127], [0, 128, 255, 255], [0, 255, 255, 0]], np.uint8)
    start, stop = crossing(a)
    assert sorted(zip(start, stop, strict=True)) == [
        (1, 5),
        (2, 6),
        (3, 7),
        (4, 5),
        (7, 11),
        (8, 9),
        (10, 11),
    ]
    with pytest.raises(ValueError, match="Undefined"):
        crossing(np.full_like(a, 127))
    with pytest.raises(ValueError, match="byte"):
        crossing(a / 255.0)


def test_signed_contrast_and_orientation():
    a = np.array([[255], [0]], np.uint8)
    edges = crossing(a)
    rgb = np.repeat(a[..., None], 3, axis=2)
    np.testing.assert_allclose(contrast(rgb, edges), [255, 0], atol=1e-12)
    rgb[0, 0] = (100, 0, 0)
    for x in (rgb, rgb[::-1]):
        np.testing.assert_allclose(contrast(x, edges), [29.9, (70.1 + 59.8) / 3])
    with pytest.raises(ValueError):
        contrast(rgb[..., 0], edges)


def test_contrast_is_image_weighted_with_paired_differences():
    boot = Paired(np.array([0, 0, 1]), [1, 1, 8])
    data = np.array([[[1, 1], [2, 1]], [[1, 1], [2, 1]], [[6, 5], [7, 5]]])
    result = summarize(data, ["source", "B2"], boot)
    assert result["luma"]["source"]["mean"] == 5
    assert result["luma"]["B2-source"]["ci95"] == [1, 1]
    assert result["chroma"]["B2-source"]["ci95"] == [0, 0]
    with pytest.raises(ValueError, match="Incomplete"):
        summarize(data[:2], ["source", "B2"], boot)
