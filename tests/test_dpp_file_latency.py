from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from scripts.portrait_val.dpp import file_latency as bench


def test_raw_trials_are_fixed_in_full_order():
    order = np.random.default_rng(913).permutation(2604)
    rows = [{"full_index": i} for i in order]
    ix = bench.indices("val", rows)
    np.testing.assert_array_equal(order[ix], np.random.default_rng(42).choice(2604, 128, False))
    assert len(set(bench.indices("dev", rows))) == 32
    assert len(set(bench.indices("smoke", rows))) == 11
    with pytest.raises(AssertionError):
        bench.indices("val", [rows[1], *rows[1:]])


def test_raw_source_without_prior_record(tmp_path):
    target = tmp_path / "source.png"
    Image.new("RGB", (240, 300), "#676767").save(target)
    detector = SimpleNamespace(detect=lambda _: None)
    with pytest.raises(ValueError, match="No face"):
        bench.raw_source(target, detector)
    lm = np.random.default_rng(29).uniform(0.2, 0.8, (478, 3)).astype("float32")
    lm[[33, 133]] = [0.32, 0.4, 0]
    lm[[362, 263]] = [0.66, 0.4, 0]
    lm[[1, 61, 291]] = [[0.5, 0.6, 0], [0.37, 0.7, 0], [0.6, 0.7, 0]]
    detector.detect = lambda x: lm if x.size == (240, 300) else None
    src = bench.raw_source(target, detector)
    assert set(src) == {"src", "inner", "box", "points", "five", "theta", "quad", "shape"}
    np.testing.assert_allclose(src["five"][:2], lm[[33, 362], :2] * 256, atol=2e-5)
    assert src["src"].shape == (256, 256, 3)
    assert src["inner"].shape == (256, 256)


def test_raw_replay_checks_nonwinner_and_file(tmp_path, monkeypatch):
    monkeypatch.setattr(bench.generate, "source", lambda _: {})
    arr = np.full((256, 256, 3), 45, np.uint8)
    target = tmp_path / "winner.png"
    image = tmp_path / "reference.png"
    mask = tmp_path / "mask.png"
    Image.fromarray(arr).save(image)
    Image.fromarray(arr).save(target)
    Image.fromarray(arr[:, :, 0]).save(mask)
    item = dict(matrix=[], local={}, scores={}, png=str(image), sha256=bench.digest(image))
    items = [dict(proxy=p, **item) for p in (6, 8)]
    expected = dict(
        choices={"Fast": 0}, attempted=4, adapted=2, expanded=False,
        mask=dict(png=str(mask)), proposals=items,
    )
    data = ([arr, arr.copy()], [], [], arr[:, :, 0], expected)
    check = bench.compare({}, None, data, expected, "Fast", target)
    assert check["same_candidates"] == 2
    data[0][1][0, 0] = 100
    with pytest.raises(AssertionError):
        bench.compare({}, None, data, expected, "Fast", target)
    data[0][1][0, 0] = 45
    Image.fromarray(arr + 1).save(target)
    with pytest.raises(AssertionError):
        bench.compare({}, None, data, expected, "Fast", target)
