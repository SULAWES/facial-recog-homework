import numpy as np
import pytest

from scripts.portrait_val.direct384 import historical
from scripts.portrait_val.direct_composite import composite, features, skin_shift


def test_full_coverage_and_rejection_of_donor_hair():
    src = np.full((256, 256, 3), 150, np.uint8)
    a = np.full_like(src, 80)
    inner = np.zeros(src.shape[:2], np.uint8)
    inner[30:220, 30:220] = 255
    points = np.full((478, 2), 128.0)
    eyes = np.array([[90.0, 95.0], [160.0, 95.0]])
    labels = np.ones((2, 256, 256), int)
    labels[0, 30:80] = 17
    labels[0, 125:130] = 6
    labels[1, 110:132] = 17
    a[110:132] = [255, 0, 0]
    b, mask, stats = composite(src, a, inner, points, eyes, labels)
    assert (mask[features(points, 70, labels[0])] == 255).all()
    assert not mask[:80].any() and mask[126, 60] < 100
    assert (b[mask == 0] == src[mask == 0]).all()
    assert (b[..., 0] == b[..., 1]).all()
    assert (b[128, 128] < 110).all()
    assert np.any((mask > 0) & (mask < 255))
    assert stats["black"] == 0
    with pytest.raises(ValueError):
        composite(src, a, inner, points, eyes, labels * 0)


def test_bounded_shift_and_insufficient_skin():
    face = np.full((12, 12, 3), [30, 200, 90], np.uint8)
    common = np.ones((12, 12), bool)
    shift, n = skin_shift(255 - face, face, common)
    assert n == 144 and max(abs(shift)) <= 30
    assert not skin_shift(255 - face, face, ~common)[0].any()


@pytest.mark.parametrize("accepted", [False, True])
def test_cplus_endpoint(accepted):
    candidate = dict(sha256="base", proxy=3, mapping=[[1, 0, 0], [0, 1, 0]], png="base.png")
    row = dict(input="image", full_index=9, source_geometry_digest="id")
    end = "edit" if accepted else "base"
    edit = dict(accepted=accepted, sha256="edit", final_sha256=end, png="edit.png")
    rec = dict(
        **row, A="base", mapping=candidate["mapping"], proxy=3, slot=0, Cplus=edit, action="reuse"
    )
    row["candidates"] = [candidate]
    a = historical(row, rec)
    assert a["sha256"] == end and a["png"].endswith(end + ".png")
    edit["final_sha256"] = "wrong"
    with pytest.raises(ValueError):
        historical(row, rec)


def test_transparent_lenses_and_brow_on_hair():
    src = np.full((256, 256, 3), 130, np.uint8)
    face = np.full_like(src, 80)
    points = np.full((478, 2), 128.0)
    points[[70, 63, 105, 66, 107, 46, 53, 52, 65, 55]] = [100, 75]
    labels = np.ones((2, 256, 256), int)
    labels[0, :82] = 17
    labels[0, 110:157, 85:160] = 6
    inner = np.full((256, 256), 255, np.uint8)
    five = np.array([[90.0, 125.0], [160.0, 125.0]])
    _, mask, _ = composite(src, face, inner, points, five, labels)
    assert not mask[:82].any()
    assert mask[128, 128] == mask[134, 104] == 255
    assert mask[111, 104] < 128
