import json
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from scripts.portrait_val.dpp import album, cases


def test_album_lossless_stored_png_values_and_paths(tmp_path):
    root = tmp_path / "album"
    for name in ("images", "detail", "candidates"):
        (root / name).mkdir(parents=True)
    rng = np.random.default_rng(4)
    tiles = [rng.integers(0, 256, size=(256, 256, 3), dtype="uint8") for _ in range(3)]
    for key in ("images", "detail", "candidates"):
        path = root / key / "0012.webp"
        album.save(path, album.sheet(tiles, 2))
        with Image.open(path) as tile:
            np.testing.assert_array_equal(np.asarray(tile)[:256, 256:512], tiles[1])
    sample = dict(rows={2: dict(v=12, pools=[{}])}, title="</script> <x>")
    archive = album.package(root, "gallery.zip", sample, [])
    with ZipFile(archive) as f:
        assert len(f.namelist()) == 4
        src = f.read("index.html").decode()
        assert "</script> <x>" not in src and "@@MANIFEST@@" not in src
        block = src.split('id="manifest" type="application/json">')[1].split("</script>")[0]
        assert json.loads(block)["title"] == sample["title"]
    assert album.inline(path).startswith("data:image/jpeg;base64,")


def test_detail_boxes_do_not_leave_canvas():
    rng = np.random.default_rng(20)
    for size in (12, 100, 400):
        points = rng.uniform(-size, size, (478, 2))
        for x, y, w, h in cases.detail(points).values():
            assert 0 <= x < x + w <= 256 and 0 <= y < y + h <= 256


def test_rescue_subsets_are_deterministic_and_post_hoc():
    y = np.arange(2604) % 7
    pred = np.tile(y[:, None, None], (1, 3, 5))
    pred[:50, 0, 0] = (y[:50] + 1) % 7
    pred[90:105, 1, 0] = (y[90:105] + 1) % 7
    d = dict(
        columns=np.array(["Dplus", "Balanced", "Fast"]), paths=np.arange(len(y)),
        original_classes=np.tile(y[:, None], (1, 5)), pred_cls=pred,
        top1_hit=np.zeros((2604, 3), bool), cosine=np.zeros((2604, 3)),
    )
    motion = dict(
        columns=np.array(["Original", "Dplus", "Balanced", "Fast"]),
        fixed=np.ones((2604, 4, 26)), visible=np.ones((2604, 26)),
    )
    groups = cases.changes(d, motion, "Balanced", "Fast")
    assert groups == cases.changes(d, motion, "Balanced", "Fast")
    assert sorted(groups["D++ · 综合 · 表情救回"]) == list(range(50))
    assert sorted(groups["D++ · 综合 · 三项丢失"]) == list(range(90, 105))


def test_severe_eye_gaps_are_reviewed_without_altering_selections():
    assert album.eye_fill({"eyes": [dict(visible=15, filled=15)] * 2}) is None
    assert album.eye_fill({
        "eyes": [dict(visible=16, filled=5), dict(visible=60, filled=10)]
    }) == 5 / 16

    def make_row(a, b):
        pool = dict(choices={"Fast": 1}, records=[dict(fill=a), dict(fill=b)])
        return dict(pools=[pool])

    rows = [make_row(.5, .25), make_row(None, .1), make_row(.1, .8), make_row(.49, .24)]
    groups, compact, audit = {}, {}, [1]
    counts = album.coverage_groups(rows, groups, compact, audit)
    assert counts == {"候选眼部缺口": 2, "入选眼部缺口": 2}
    assert groups == compact
    assert audit == [1, 2, 0] and groups["候选与赢家"] == audit
    assert rows[0]["proof"] == [(0, 0), (0, 1)]
    assert rows[2]["proof"] == [(0, 1)] and not rows[3]["pools"]
    assert all(rows[j]["pools"][0]["choices"] == {"Fast": 1} for j in audit)


def test_extension_keeps_selected_proxy_and_every_previous_trial():
    old = dict(
        arms={"Scout": {"proxy": 10}}, winners={"Scout": 10},
        pools=[dict(choices={"Scout": 0}, records=[10, 11])],
    )
    extra = dict(
        arms={"Scout": {"proxy": 10}, "ScoutEye": {"proxy": 10, "corrected": True}},
        winners={"Scout": 10, "ScoutEye": 10},
        pools=[dict(choices={"Scout": 0, "ScoutEye": 2}, records=[10, 11, 10])],
    )
    bad = dict(extra, winners={"Scout": 10, "ScoutEye": 11})
    with pytest.raises(ValueError, match="choices"):
        album.add_pool(old, bad)
    with pytest.raises(ValueError, match="choices"):
        album.add_pool(old, dict(extra, pools=[dict(choices=extra["pools"][0]["choices"],
                                                   records=[10, 12, 10])]))
    album.add_pool(old, extra)
    assert old["pools"] == extra["pools"]
    assert old["arms"]["ScoutEye"]["corrected"]


def test_routes_mark_the_exact_render_even_when_both_searches_share_a_proxy():
    def image(png):
        return dict(proxy=3, png=png, sha256=png, layer={}, mix={})

    a, b = image("a"), image("b")
    pools = [
        dict(choices={"Legacy": 0}, records=[b] * 17),
        dict(choices={"Scout": 0}, records=[a] * 3),
    ]
    row = dict(arms={}, winners={}, pools=pools)
    names = dict(ScoutOld=0, Cascade=2, Union=2)
    result = dict(choices=names, size=2, extra=True, ScoutOld=a, Cascade=b, Union=b)
    album.tag_routes(row, result)
    assert row["arms"]["Cascade"]["png"] == "b"
    assert pools[0]["choices"] == {"Legacy": 0, "Union": 0, "Cascade": 0}
    assert pools[1]["choices"] == {"Scout": 0, "ScoutOld": 0}
    empty = dict(arms={}, winners={}, pools=pools)
    with pytest.raises(ValueError, match="Unavailable"):
        album.tag_routes(empty, dict(result, extra=False))
    with pytest.raises(ValueError, match="Wrong route"):
        album.tag_routes(dict(empty, arms={}), dict(result, Union=a))
