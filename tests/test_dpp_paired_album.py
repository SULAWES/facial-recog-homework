import numpy as np
import pytest

from scripts.portrait_val.dpp import paired_album as gallery
from scripts.portrait_val.dpp import rank, report


def fixture(offset, extra=False):
    props = [dict(proxy=28 + j, sha256=f"{offset}-{j}") for j in range(16)]
    choice = {k: j for j, k in enumerate(rank.STANDARD)}
    if extra:
        props.append(props[choice["Balanced"]])
        choice["Refined"] = 16
    return dict(
        pools=[dict(records=props, choices=choice)],
        arms={k: props[slot] for k, slot in choice.items()},
    )


def test_paired_gallery_shares_order_but_not_pixels_or_correction_slot():
    a, b = fixture(0, True), fixture(1)
    record = gallery.paired_row(a, b)
    assert len(gallery.COLUMNS) == 12
    assert all(len(p["records"]) == 16 for p in record["pools"])
    assert "Refined" not in record["arms"]
    assert record["winners"]["Legacy"] == record["winners"]["FixedLegacy"]
    assert record["arms"]["FixedLegacy"]["sha256"] != record["arms"]["Legacy"]["sha256"]
    b["pools"][0]["records"][7]["proxy"] = 48
    with pytest.raises(ValueError, match="matched"):
        gallery.paired_row(a, b)
    a["pools"][0]["choices"]["Legacy"] = 16
    with pytest.raises(ValueError, match="slot"):
        gallery.paired_row(a, fixture(1))


def test_visual_changes_are_after_scoring_and_keep_unweighted_paired_failures():
    p = dict(
        columns=np.array(["Same", "Legacy"]), original_classes=np.zeros((4, 1), int),
        pred_cls=np.zeros((4, 2, 1), int), cosine=np.zeros((4, 2)),
        top1_hit=np.zeros((4, 2), bool),
    )
    before = gallery.events(p)
    p["pred_cls"][0, 0, 0] = 1
    p["top1_hit"][1, 0] = True
    p["cosine"][2, 0] = report.TAU
    after = gallery.events(p)
    groups, compact, featured = {}, {}, []
    gallery.highlight(groups, compact, featured, before, after)
    assert len(groups) == len(featured) == 2
    assert compact == groups
    assert sorted(len(v) for v in groups.values()) == [1, 3]
    assert set(featured) <= {0, 1, 2}
