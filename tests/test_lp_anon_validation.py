import json
import re

import numpy as np
import pytest

from scripts.portrait_val.anon import validation as val


def test_confirmation_sections_preserve_random_draw_and_class_sample():
    n = 2220
    labels = np.arange(n) % 7
    truth = np.repeat(labels[:, None], 5, axis=1)
    pred = np.repeat(truth[:, None, :], 4, axis=1)
    pred[10:25, 0, 0] = (labels[10:25] + 1) % 7
    pred[30:50, 3, 0] = (labels[30:50] + 2) % 7
    groups = val.sections(dict(original_classes=truth, pred_cls=pred))
    assert groups["随机 32 张"] == np.random.default_rng(42).choice(n, 32, replace=False).tolist()
    assert groups["预检 6 张"] == list(range(6))
    assert set(groups["残差 · 救回 6 张"]).issubset(range(10, 25))
    assert set(groups["16 对 4 · 丢失 6 张"]).issubset(range(30, 50))
    assert len(groups) == 4
    with pytest.raises(ValueError):
        val.sections(dict(original_classes=truth[:384]))


def test_page_round_trip_and_no_unrelated_proxies(tmp_path):
    info = {i: dict(ix=i + 9, p=[1, 2, 2]) for i in range(3)}
    bank = {0: b"unused", 1: b"first", 2: b"second"}
    out = tmp_path / val.part_name(0)
    val.page(out, {"</script>": [2, 0]}, info, {2: b"x", 0: b"y"}, bank, 0)
    html = out.read_text()
    payload = json.loads(re.search("const db=(.+);", html)[1])
    assert payload["groups"] == {"</script>": [2, 0]}
    assert list(payload["rows"]) == ["2", "0"]
    assert 'id="p0"' not in html and 'id="s1"' not in html
    assert "/*INDEX*/" not in html and "<!--TILES-->" not in html
    assert html.count('type="application/octet-stream"') == 4
    assert val.part_name(1) == "part_01.html"
    with pytest.raises(ValueError):
        val.page(tmp_path / "bad.html", {"not-there": [1]}, info, {}, bank)


def test_compact_validation_keeps_census_and_replication_separate():
    def record(n, v):
        scores = dict(mean=v, ci95=[v - 0.01, v + 0.01])
        return dict(n=n, columns=["Dplus"], threshold=0.4, metrics={"tar": {"Dplus": scores}})

    dev = record(384, 0.16)
    extra = record(2220, 0.17)
    census = record(2604, 0.18)
    extra.update(
        columns=val.replicate.NAMES,
        identities=105,
        overlapping_identities=102,
        paths=["omit-me"],
        transitions={},
        diagnostics=dict(private_and_retained=dict(Dplus={})),
    )
    diagnostic = dict(transfer=dict(groups={"First-First0": {"main": {}}}))
    result = val.compact(dev, extra, census, diagnostic)
    assert "omit-me" not in val.encoded(result)
    assert [result["metrics"]["tar"][k][0] for k in ("dev", "Dplus", "full")] == [0.16, 0.17, 0.18]
    with pytest.raises(ValueError):
        val.compact(dev, census, extra, diagnostic)
