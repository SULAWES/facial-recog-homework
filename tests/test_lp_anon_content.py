from hashlib import sha256

import numpy as np
import pytest
from PIL import Image

from scripts.portrait_val.anon import content, pool


def hexes(seq, size=64):
    return [f"{i:0{size}x}" for i in seq]


def test_single_link_before_sampling_includes_an_unused_bridge():
    # 0 and 255 are eight bits apart. 15 joins them at distance four.
    files = hexes(range(6))
    phashes = hexes([0, 255, 15, 65535, 0xAAAA0000, 0xCCCC0000], 16)
    keep, groups = content.distinct(files, files, phashes)
    assert groups[0] == groups[1] == groups[2]
    np.testing.assert_array_equal(keep, [0, 3, 4, 5])
    y = np.array([1, 1, 1, 2, 2, 3])
    np.testing.assert_array_equal(pool.select(y, keep, train=2, val=1), [0, 3, 5])
    with pytest.raises(ValueError, match="Insufficient"):
        pool.select(y, keep, train=4, val=1)


def test_different_paths_same_file_or_identical_canvas_are_excluded():
    files = hexes([1, 1, 2, 3])
    canvases = hexes([0, 1, 0, 3])
    hashes = hexes([0, 0xFF, 0xFFFF, 0xFFFFFF], 16)
    keep, _ = content.distinct(files, canvases, hashes)
    np.testing.assert_array_equal(keep, [0, 3])
    with pytest.raises(ValueError, match="fingerprint"):
        content.distinct(files, canvases, [*hashes[:3], "xyz"])


def test_content_bound_to_rgb_even_when_filenames_differ(tmp_path):
    x = np.zeros((256, 256, 3), np.uint8)
    x[12:58, 50:120, 0] = 190
    for level in (0, 8):
        path = tmp_path / f"rgb_{level}.png"
        Image.fromarray(x).save(path, compress_level=level)
    a, b = sorted(tmp_path.glob("*.png"))
    assert a.read_bytes() != b.read_bytes()
    assert content.fingerprint(a, x) == content.fingerprint(b, x)
    canvas, value = content.fingerprint(a, x)
    record = dict(
        signature=sha256(a.read_bytes()).hexdigest(), canvas=canvas, phash=value, cluster=0
    )
    plan = dict(phash_distance=4, items=[record])
    content.verify(plan)
    content.verify_canvases(x[None], [record])
    with pytest.raises(ValueError, match="Repeated"):
        content.verify(dict(plan, items=[record, {**record, "cluster": 1}]))
    with pytest.raises(ValueError, match="Unverified"):
        content.verify(dict(items=[record]))
    with pytest.raises(ValueError, match="selected canvas"):
        content.verify_canvases(255 - x[None], [record])
