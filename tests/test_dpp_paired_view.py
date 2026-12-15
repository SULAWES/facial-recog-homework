import hashlib
import io
import json
from collections import Counter
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from scripts.portrait_val.dpp import paired_view as study


def test_balanced_order_and_controls():
    order = np.random.default_rng(52).permutation(2604).tolist()
    random = np.random.default_rng(42).choice(order, 32, False).tolist()
    arms = ["Refined", "ScoutEye"]
    meta = dict(
        groups={"全量随机 32": random, "完整 Val": order}, audit=arms,
        rows={str(j): {"v": i} for i, j in enumerate(order)},
    )
    jobs = study.design(meta)
    assert study.design(meta) == jobs
    assert len(jobs) == 80
    for k in random:
        rows = [j for j, job in enumerate(jobs) if job[0] == k]
        assert len(rows) == 2 and rows[1] - rows[0] >= 32
        assert {study.label(jobs[j])[0] for j in rows} == set(arms)
    labels = Counter(tuple(study.label(t)) for t in jobs)
    for key in arms:
        assert labels[key, True] == labels[key, False] == 16
    assert labels["Equal", False] == 8
    assert labels["Original", False] == labels["Original", True] == 4
    meta["groups"]["全量随机 32"].reverse()
    with pytest.raises(ValueError, match="random"):
        study.design(meta)


def test_swaps_require_consistent_choices():
    assert study.parse("A, B", True) == "BA"
    assert study.parse("U T", False) == "UT"
    assert study.parse("A B because", False) is None
    jobs = [[0, "Dplus", "Scout"], [0, "Refined", "Dplus"], [1, "Dplus", "Dplus"]]
    result = study.counts(jobs, [["AB", "AB"], ["AB", "AT"], ["TT", "TT"]])
    assert result["Scout"]["motion"] == {"baseline": 1}
    assert result["Scout"]["natural"] == {"other": 1}
    assert result["Refined"]["motion"] == {"other": 1}
    assert result["Refined"]["natural"] == {"unstable": 1}
    assert result["Equal"]["natural"] == {"tie": 1}
    with pytest.raises(ValueError):
        study.counts(jobs, [[None, "AB"]])


def test_portable_review_has_no_key_inside_questionnaire(tmp_path):
    buf = io.BytesIO()
    Image.new("RGB", (768, 256), (12, 32, 11)).save(buf, "WEBP", lossless=True)
    gallery = tmp_path / "test.zip"
    with ZipFile(gallery, "x") as archive:
        archive.writestr("images/0003.webp", buf.getvalue())
    token = hashlib.sha256(gallery.read_bytes()).hexdigest()
    data = dict(v=3, eyes=[0, 0, 120, 50], mouth=[10, 60, 70, 40])
    meta = dict(rows={"1": data}, names=["Original", "Dplus", "Refined"])
    with ZipFile(gallery) as archive:
        study.pack(tmp_path, archive, meta, [[1, "Refined", "Dplus"]], token)
    with ZipFile(tmp_path / "paired.zip") as out:
        assert set(out.namelist()) == {"questions.html", "key.json", "README.txt"}
        page = out.read("questions.html").decode()
        assert "Refined" not in page and 'connect-src \'none\'' in page
        assert "data:image/webp;base64," in page and token in page
        assert json.loads(out.read("key.json"))["key"] == [["Refined", True]]
