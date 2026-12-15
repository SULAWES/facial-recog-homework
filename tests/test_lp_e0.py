"""Contracts independent of the private archive, CUDA and the ONNX files."""

import io

import numpy as np
import pytest
import torch
from PIL import Image

from scripts.portrait_val.e0 import archive as a
from scripts.portrait_val.e0 import compose, generate, model, recovery
from scripts.portrait_val.protocol import write


def test_historical_indices_require_the_exact_sample_and_group_order():
    assert a.RANDOM[:3] == [30, 169, 268] and a.group(287) == "diagnostic20"
    rest = [287, 121, 215, 170, 14, 7, 24, 71, 29, 329, 13, 4, 69, 104, 32, 27, 234, 54, 17, 3]
    data = dict(
        sample={"a": a.RANDOM, "b": [47, 311, *rest], "c": [3, 7]},
        columns=a.COLUMNS,
        count=384,
        unique=52,
        sha256={"sample.html": a.SAMPLE},
        frozen={"dp_clean": a.EVALUATED},
    )
    assert a.indices(data) == a.RANDOM + rest
    data["sample"]["a"] = a.RANDOM[::-1]
    with pytest.raises(ValueError):
        a.indices(data)
    data["sample"]["a"] = a.RANDOM
    data["sha256"]["sample.html"] = "same-numbers-other-split"
    with pytest.raises(ValueError):
        a.indices(data)


def test_old_proxy_must_not_be_used_as_partner():
    tile = dict(proxy=34, partner=43)
    bank = [dict(proxy=x, png=f"{x}.png", sha256="abc") for x in range(16)]
    bank[7].update(proxy=43, png="outputs/val/anonymized/liveportrait_anon/dp_clean/0047/07.png")
    item = dict(
        index=47,
        choice=dict(proxy=43, slot=7),
        proposals=bank,
        A=dict(proxy=34),
        Dplus=bank[7].copy(),
    )
    assert a.selected(item, tile, 47) == 7
    with pytest.raises(ValueError):
        a.selected(item, {**tile, "partner": 34}, 47)
    item["Dplus"]["png"] = bank[7]["png"].replace("dp_clean", "remaining")
    with pytest.raises(ValueError):
        a.selected(item, tile, 47)


def test_pixels_in_all_three_historical_tiles_must_match(tmp_path):
    proxy = Image.new("RGB", (1024, 1024), "teal")
    src = np.zeros((256, 256, 3), np.uint8)
    output = src + 23
    tile = dict(
        rgb={
            k: a.fingerprint(x.tobytes())
            for k, x in (("source", src), ("partner", proxy.resize((256, 256))), ("Dplus", output))
        }
    )
    a.verify_tiles(src, proxy, output, tile)
    src[0, 0, 0] = 1
    with pytest.raises(ValueError):
        a.verify_tiles(src, proxy, output, tile)
    fake = io.BytesIO()
    proxy.save(fake, "PNG")
    f = tmp_path / "old.png"
    f.write_bytes(fake.getvalue())
    with pytest.raises(ValueError):
        a.checked(f, a.SAMPLE)


@pytest.mark.parametrize("size", [112, 256])
def test_identity_warp_pixels_and_rgb_nchw_contract(size):
    rgb = np.full((size, size, 3), [0, 127, 255], np.uint8)
    crop, matrix = model.align(rgb, model.TEMPLATE[size] * size, size)
    np.testing.assert_allclose(matrix, np.eye(2, 3), atol=2e-5)
    np.testing.assert_array_equal(crop, rgb)
    x = model.tensor(crop)
    assert x.dtype == np.float32 and x.flags.c_contiguous
    assert x.shape == (1, 3, size, size)
    np.testing.assert_allclose(x[0, :, 9, 9], [-1, -1 / 255, 1], atol=1e-8)
    with pytest.raises(ValueError):
        model.align(rgb, np.ones((5, 2)), size)


class DummySession:
    def __init__(self):
        self.calls = 0

    def run(self, names, feed):
        self.calls += 1
        assert list(feed) == ["source", "target"]
        assert names == ["output", "mask", model.FACE, "source", "target"]
        s, t = feed.values()
        np.testing.assert_array_equal(s[0, :2], np.array([0.6, 0.8], np.float32))
        m = np.full((1, 1, 256, 256), 0.25, np.float32)
        unmixed = np.ones(t.shape, dtype=np.float16)
        return t * (1 - m) + m * unmixed, m, unmixed, s, t


def dummy_inputs():
    embedding = np.zeros((1, 512), np.float32)
    embedding[0, :2] = [3, 4]
    return embedding, np.arange(256 * 256 * 3, dtype=np.uint8).reshape(256, 256, 3)


def test_repeat_loads_saved_output_checks_input_readbacks_and_raw_layer(tmp_path):
    emb, crop = dummy_inputs()
    swap = DummySession()
    for _ in range(2):
        result = generate.once(tmp_path, {"index": 7}, swap, emb, crop)
        audit = model.check_forward(result, emb, crop)
        assert audit["target_max_error"] == audit["source_max_error"] == 0
        assert audit["source_l2"] == 1 and audit["native_max_error"] == 0
        assert not np.array_equal(result["unmixed"], result["output"])
    assert swap.calls == 1
    for k in ("source", "target"):
        altered = result[k].copy()
        altered.flat[0] += 0.01
        with pytest.raises(AssertionError):
            model.check_forward({**result, k: altered}, emb, crop)
    with pytest.raises(ValueError, match="native|blend"):
        model.check_forward({**result, "output": result["target"]}, emb, crop)
    with pytest.raises(ValueError):
        model.normalized(emb * 0)
    with pytest.raises(ValueError):
        generate.once(tmp_path, {"index": 8}, swap, emb, crop)
    assert swap.calls == 1


def test_interruption_must_not_trigger_second_pass(tmp_path):
    swap = DummySession()
    write(tmp_path / "attempt.json", {"index": 3})
    with pytest.raises(ValueError, match="No retry"):
        generate.once(tmp_path, {"index": 3}, swap, *dummy_inputs())
    assert swap.calls == 0


def test_borrowed_passthrough_values_are_owned_before_feed_expires():
    class Aliasing(DummySession):
        def run(self, names, feed):
            self.bound = feed
            return super().run(names, feed)

    swap = Aliasing()
    emb, crop = dummy_inputs()
    result = model.infer(swap, emb, crop)
    for k in ("source", "target"):
        assert not np.shares_memory(result[k], swap.bound[k])
        swap.bound[k].fill(42)
    assert recovery.audit({}, result, emb, crop)["method"] == "live"


def test_replay_requires_the_saved_id_suffix_and_original_raw_result(monkeypatch, tmp_path):
    monkeypatch.setattr(recovery.files, "source_path", lambda *_: tmp_path)
    emb, crop = dummy_inputs()
    saved = model.infer(DummySession(), emb, crop)
    saved["source"][0, :8] = -3
    saved["target"][:] = -9
    saved["mask"].fill(0.005)
    saved["output"] = model.tensor(crop) * 0.995 + 0.005
    values = {k: saved[k] for k in ("mask", "unmixed", "output")}

    def record():
        np.savez(tmp_path / "forward.npz", **saved)
        return {"carried": recovery.files.fingerprints(tmp_path), "index": 30}

    p = record()
    evidence = recovery.audit(p, values, emb, crop)
    assert recovery.valid(p, evidence) and evidence["method"] == "wrapper_replay"
    assert evidence["live_identity_matches"] == 504
    assert "source_max_error" not in evidence
    assert not recovery.valid({}, evidence)
    with pytest.raises(AssertionError):
        recovery.audit(p, {**values, "output": -values["output"]}, emb, crop)
    saved["source"][0, 9] = 0.001
    with pytest.raises(AssertionError):
        recovery.audit(record(), values, emb, crop)


def test_inverse_grid_samples_forward_affine_with_pixel_centre_coordinates():
    m = np.array([[1.0, 0, 10], [0, 1.0, -4]])
    x = torch.arange(256.0).reshape(1, 1, 1, 256).expand(1, 1, 256, 256)
    y = compose.project(x, m)
    assert y[0, 0, 100, 44].item() == pytest.approx(54, abs=1e-4)
    good = compose.bounds(m)
    assert good.sum() == 246 * 252 and not good[0, 0] and not good[255, 246]
    assert good[4, 245]


def test_pinned_weight_config():
    cfg = model.settings()
    assert cfg["swap"]["file"] == "hyperswap_1a_256.onnx"
    assert cfg["identity"]["template"] == "arcface_112_v2"
    assert cfg["swap"]["template"] == "arcface_128"
    assert cfg["source"] == "L2(ArcFace(Dplus.partner))"
