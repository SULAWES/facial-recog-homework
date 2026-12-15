"""Local, non-face fixtures for the optional on-host visual inspection."""

import hashlib
import io
import json
from zipfile import ZipFile

import pytest
from PIL import Image

from scripts.portrait_val.dpp import visual_check as qc


def test_offline_and_narrow_codes():
    for event in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
        with pytest.raises(PermissionError):
            qc.block_network(event, ())
    qc.block_network("open", ())
    assert qc.parse("some other output", False) is None
    assert qc.parse("A 10010020\nB 01000000 more", False) is None
    assert qc.parse("A 10010021 B 01000000", True) == ["01000000", "10010021"]
    a = qc.parse("A 10010021\nB 01000000", False)
    b = qc.parse("A: 01000200\nB: 10000001", True)
    assert qc.stable(a, b) == [["closure", "occlusion"], ["gaze"]]
    assert qc.stable(a, b, layer=True) == [["closure"], ["gaze"]]
    assert qc.stable(a, None) is None


def test_groups_and_swapped_sheet(tmp_path):
    meta = dict(
        names=["Original", "Dplus", "Balanced", "Fast"], audit=["Balanced", "Fast"],
        groups={k: [11, 12, 13] for k in qc.TOPICS},
        rows={j: dict(v=j, eyes=[50, 30, 80, 30], mouth=[40, 120, 60, 30]) for j in range(2604)},
    )
    meta["groups"].update({"历史七例": list(range(7)), "全量随机 32": list(range(100, 132))})
    tasks = qc.plan(meta, False)
    assert len(set(tasks)) == len(tasks) == 2 * (7 + 32 + 2) + 14 + 8
    assert len(qc.plan(meta, True)) == 3
    index = (qc.TAG + json.dumps(meta) + "</script>").encode()
    seal = dict(index=hashlib.sha256(index).hexdigest())
    buf = io.BytesIO()
    tile = Image.new("RGB", (1024, 256))
    for i, color in enumerate(("red", "blue", "lime", "yellow")):
        tile.paste(color, (256 * i, 0, 256 * (i + 1), 256))
    tile.save(buf, "WEBP", lossless=True)
    target = tmp_path / "complete.zip"
    with ZipFile(target, "x") as z:
        z.writestr("index.html", index)
        z.writestr("images/0000.webp", buf.getvalue())
        z.writestr("detail/0000.webp", buf.getvalue())
    with ZipFile(target) as z:
        data = qc.metadata(z, seal)
        with pytest.raises(ValueError, match="Wrong album"):
            qc.metadata(z, dict(index="0" * 64))
        row, views = qc.views(z, data, tasks[0])
        normal = qc.board(row, views, False)
        swapped = qc.board(row, views, True)
        for y in (180, 380, 505):
            assert normal.getpixel((160, y)) == swapped.getpixel((160, y)) == (255, 0, 0)
            assert normal.getpixel((480, y)) == swapped.getpixel((800, y)) == (0, 0, 255)
            assert normal.getpixel((800, y)) == swapped.getpixel((480, y)) == (0, 255, 0)
        with pytest.raises(ValueError, match="Incorrect tile"):
            qc.views(z, data, (0, "layer", "Fast"))
        assert qc.views(z, data, (0, "layer", "Balanced"))[1][1].tobytes() == views[0].tobytes()
        with pytest.raises(ValueError, match="Bad zoom"):
            qc.board(dict(row, eyes=[-1, 13, 20, 20]), views, False)


def test_stress_panel_takes_same_candidate_before_and_after_composite(tmp_path):
    tile = Image.new("RGB", (1024, 768), "white")
    tile.paste("lime", (0, 512, 256, 768))
    tile.paste("red", (768, 512, 1024, 768))
    buf = io.BytesIO()
    tile.save(buf, "WEBP", lossless=True)
    target = tmp_path / "sample.zip"
    meta = dict(
        names=["Original", "Dplus", "Balanced", "Fast"], audit=["Balanced", "Fast"],
        rows={"9": dict(v=36, proof=[{}])},
    )
    with ZipFile(target, "x") as z:
        for folder in ("detail", "images"):
            z.writestr(f"{folder}/0036.webp", buf.getvalue())
    with ZipFile(target) as z:
        row, images = qc.views(z, meta, (9, "gap", 0))
        assert row["v"] == 36 and images[0].getpixel((0, 0)) == (255, 255, 255)
        assert images[1].getpixel((0, 0)) == (0, 255, 0)
        assert images[2].getpixel((0, 0)) == (255, 0, 0)
        with pytest.raises(ValueError):
            qc.views(z, meta, (9, "gap", 1))
