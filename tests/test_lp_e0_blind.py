import copy
import io

import pytest
from PIL import Image

from scripts.portrait_val.e0 import archive as a
from scripts.portrait_val.e0 import blind

IDS = a.RANDOM + [
    287,
    121,
    215,
    170,
    14,
    7,
    24,
    71,
    29,
    329,
    13,
    4,
    69,
    104,
    32,
    27,
    234,
    54,
    17,
    3,
]


def test_side_balance_within_each_group_and_no_answer_in_public_page():
    k = blind.schedule(IDS, "fe" * 32)
    assert k == blind.schedule(IDS, "fe" * 32)
    assert k != blind.schedule(IDS, "ac" * 32)
    assert sorted(t["index"] for t in k["trials"]) == sorted(IDS)
    assert all({t["L"], t["R"]} == {"Dplus", "E0"} for t in k["trials"])
    for g, n in zip(blind.GROUPS, (16, 10), strict=True):
        assert sum(t["L"] == "E0" and t["group"] == g for t in k["trials"]) == n
    raw = blind.render_html("ca" * 32, [b"one"] * 52)
    for fragment in [
        b"Dplus",
        b"D+",
        b"E0",
        b"partner",
        b"hyperswap",
        b"random32",
        b"diagnostic20",
        k["seed"].encode(),
        b"<script src=",
        b"@@",
    ]:
        assert fragment not in raw
    assert blind.unpack(raw) == [b"one"] * 52
    with pytest.raises(ValueError):
        blind.schedule(IDS[:-1] + [IDS[0]], "fe" * 32)


def test_lossless_original_in_centre_and_no_original_substitution():
    src = Image.new("RGB", (256, 256), "red")
    candidate = Image.new("RGB", (256, 256), "teal")
    raw = blind.strip(src, candidate, None)
    with Image.open(io.BytesIO(raw)) as im:
        assert im.size == (768, 256)
        assert im.crop((0, 0, 256, 256)).tobytes() == candidate.tobytes()
        assert im.crop((256, 0, 512, 256)).tobytes() == src.tobytes()
        assert im.crop((512, 0, 768, 256)).tobytes() != src.tobytes()
    with pytest.raises(ValueError):
        blind.strip(None, candidate, src)


def test_two_axes_can_tie_and_human_and_ai_are_not_interchangeable():
    key = blind.schedule(IDS, "af" * 32)
    rows = [dict(trial=i + 1, natural="L", motion="T", note="") for i in range(52)]
    ballot = dict(kind="ai", schema=blind.SCHEMA, album="abc", answers=rows)
    blind.validate(ballot, "abc", "ai")
    totals = blind.decode(key, ballot)["totals"]
    assert totals["random32"]["natural"] == {"E0": 16, "Dplus": 16, "T": 0, "U": 0}
    assert totals["diagnostic20"]["motion"]["T"] == 20
    for invalid in (("def", "ai"), ("abc", "human")):
        with pytest.raises(ValueError):
            blind.validate(ballot, *invalid)
    for edit in ({"trial": 2}, {"motion": None}, {"natural": "Dplus"}, {"note": "." * 700}):
        changed = copy.deepcopy(ballot)
        changed["answers"][0].update(edit)
        with pytest.raises(ValueError):
            blind.validate(changed, "abc", "ai")
