import base64
import io
import json
import re

import numpy as np
import pytest
from PIL import Image

from scripts.portrait_val.anon import evidence, gallery


def test_cases_fixed_class_rotation_and_sign():
    y = np.array([2, 3, 1, 1, 3, 1, 0, 0, 0, 0])
    p = np.array([2, 0, 3, 0, 3, 1, 0, 2, 3, 0])
    q = np.array([3, 3, 1, 1, 2, 1, 0, 0, 0, 3])
    rescued, lost = gallery.cases(y, p, q)
    assert rescued == [7, 2, 1, 8, 3]
    assert lost == [9, 0, 4]
    assert gallery.cases(y, p, p) == ([], [])


def test_embedded_lossless_roundtrip(tmp_path):
    rgb = np.random.default_rng(7).integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    blob = gallery.lossless([Image.fromarray(rgb), Image.fromarray(255 - rgb)])
    dst = tmp_path / "sample.html"
    gallery.album(
        dst,
        {"历史同序": [33], "对照": [33]},
        ["source", "proxy"],
        ["angry"],
        {33: dict(truth=0, proxy=17, partner=None, fallback=False, pred=[])},
        {33: blob},
    )
    html = dst.read_text()
    assert html.count('id="s33"') == 1 and "/*INDEX*/" not in html
    assert "https://" not in html and "http://" not in html
    manifest = json.loads(re.search(r"const db=(.+);", html)[1])
    assert list(manifest["groups"]) == ["历史同序", "对照"]
    image = base64.b64decode(re.search(r'id="s33">([^<]+)<', html)[1], validate=True)
    with Image.open(io.BytesIO(image)) as im:
        np.testing.assert_array_equal(np.array(im), np.hstack([rgb, 255 - rgb]))
    with pytest.raises(ValueError):
        gallery.lossless([Image.new("L", (256, 256))])
    with pytest.raises(ValueError):
        gallery.album(dst, {"bad": [42]}, [], [], {}, {})


def test_joint_success_requires_both_privacy_checks():
    labels = np.repeat([1, 2, 3, 4], 2)
    yes = np.ones(8, dtype=bool)
    no = ~yes
    d = dict(
        labels=labels,
        weights=np.ones(8),
        cosine=np.array([[0.31, 0.30]] * 8),
        top1_hit=np.stack([no, [True, False] * 4], axis=1),
        original_classes=np.zeros((8, 1), int),
        pred_cls=np.zeros((8, 2, 1), int),
    )
    d["pred_cls"][1, 1, 0] = 1
    result = evidence.outcomes(d, dict(columns=["A", "B"], threshold=0.31, classes=["neutral"]))
    assert result["verification_pairs"]["B-A"]["stopped_matching"] == 8
    assert result["private_and_retained"]["B-A"]["mean"] == 3 / 8


def test_teacher_divergence_and_class_axis():
    from scripts.portrait_val.anon.auxiliary import js

    a = np.array([[0.25, 0.75]])
    b = np.array([[0.25, 0.75], [0.0, 1.0], [1.0, 0.0]])
    value = js(a, b)
    assert value[0] == 0 and 0 < value[1] < value[2] <= np.log(2)
    np.testing.assert_array_equal(value, js(b, a))


def test_summary_keeps_aggregates_only(tmp_path):
    report = dict(
        columns=["A", "B"],
        classes=["neutral"],
        paths=["do-not-embed"],
        metrics=dict(tar={"B-A": dict(mean=0.1, ci95=[0.03, 0.2])}),
        transitions={"B-A": dict(all=dict(rescued=3, lost=5))},
    )
    file = tmp_path / "summary.html"
    gallery.summary_page(report, file)
    html = file.read_text()
    compact = json.loads(re.search(r"const db=(.+);", html)[1])
    assert compact["flips"]["B-A"] == [3, 5]
    assert compact["metrics"]["tar"]["B-A"] == [0.1, 0.03, 0.2]
    assert "do-not-embed" not in html and "/*DATA*/" not in html


def test_auxiliary_batch_is_invariant_to_panel_size():
    from scripts.portrait_val.anon.auxiliary import fixed_images

    for n in (2, 3, 4, 5):
        panel = list(range(n))
        out = fixed_images(panel)
        assert len(out) == 5
        assert out[:n] == panel and out[n:] == [n - 1] * (5 - n)
        assert len(panel) == n
    for n in (0, 1, 6):
        with pytest.raises(ValueError):
            fixed_images(list(range(n)))


def test_group_effects_keep_the_original_denominators():
    from scripts.portrait_val.anon.diagnose import conditional, coverage
    from scripts.portrait_val.motion_metrics import Paired

    boot = Paired(np.arange(384) % 102, np.ones(384))
    before, after = np.ones(384), np.tile([0, 1], 192)
    out = conditional(before, after, after > 0, boot)
    assert out["interaction"]["mean"] == 1
    assert out["yes"]["n"] == out["no"]["n"] == 192
    with pytest.raises(ValueError):
        conditional(before, after, before > 0, boot)
    gain = np.arange(384)
    result = coverage(gain, before, 1 - gain / 384, 0.5, boot)
    assert result["largest_minus_smallest"]["mean"] == -1
    assert result["rho"] == pytest.approx(-1)
