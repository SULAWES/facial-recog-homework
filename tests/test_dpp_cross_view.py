import json
from zipfile import ZipFile

import pytest

from scripts.portrait_val.dpp import cross_view as cross


def sample(kind):
    return {
        "names": list(dict.fromkeys(["Original", "Dplus", *cross.COLUMNS[kind]])),
        "groups": {g: list(range(7 if j == 0 else 32)) for j, g in enumerate(cross.GROUPS)},
        "rows": {str(i): dict(v=100 + i, p=dict(Dplus=i), eyes=[1, 2, 3, 4],
                              mouth=[5, 6, 7, 8], pools="must stay private") for i in range(32)},
    }


def test_cross_gallery_requires_shared_order_crop_and_baseline():
    x = sample("fixed")
    y = sample("route")
    z = cross.manifest(x, y)
    assert z["layout"]["FixedLegacy"] == ["fixed", 2]
    assert z["layout"]["ScoutOld"] == ["route", 2]
    assert len(z["rows"]) == 32 and "private" not in json.dumps(z)
    for key in ("v", "eyes", "mouth", "p"):
        y = sample("route")
        y["rows"]["1"][key] = {"Dplus": 3} if key == "p" else 0
        with pytest.raises(ValueError, match="record"):
            cross.manifest(x, y)
    y = sample("route")
    y["groups"][cross.GROUPS[0]].reverse()
    with pytest.raises(ValueError, match="groups"):
        cross.manifest(x, y)


def test_overview_uses_existing_sheets_only(tmp_path):
    files = set()
    for k in ("fixed", "route"):
        root = tmp_path / f"dpp_{k}_album"
        root.mkdir()
        with ZipFile(root / "review.zip", "x") as z:
            z.writestr("index.html", cross.TAG + json.dumps(sample(k)) + "</script>")
        files.update(f"{root.name}/album/images/{100+i:04}.webp" for i in range(32))
    page, n = cross.page(tmp_path, files)
    assert n == 32 and b"@@CROSS@@" not in page and b"private" not in page
    files.pop()
    with pytest.raises(ValueError, match="sheet"):
        cross.page(tmp_path, files)
