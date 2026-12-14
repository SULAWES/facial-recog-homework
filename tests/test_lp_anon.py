from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.portrait_val.anon import contract, fusion


def sample():
    src = np.full((256, 256, 3), 100, np.uint8)
    face = np.full_like(src, [220, 145, 128])
    inner = np.zeros(src.shape[:2], np.uint8)
    inner[60:195, 60:195] = 255
    points = np.full((478, 2), 128.0)
    eyes = np.array([[90.0, 102.0], [165.0, 102.0]])
    labels = np.zeros((2, 256, 256), int)
    labels[0, 35:220, 40:220] = 1
    labels[0, :45, :] = 17
    labels[1, 65:180, 70:195] = 1
    face[labels[1] == 0] = [255, 0, 0]
    labels[0, 90:116, 80:164] = 6
    return src, face, inner, points, eyes, labels


@pytest.mark.parametrize("arm", ["B1", "B2"])
def test_expanded_coverage_core_grad_and_gray_scene(arm):
    example = sample()
    x, face = example[:2]
    fixed, info = fusion.prepare(*example)
    f = {k: torch.from_numpy(v[None]) for k, v in fixed.items()}
    assert info["beyond_oval"] > 0 and info["donor_gap"] > 0 and not info["dark_lenses"]
    assert fixed["alpha"][100, 110] == 255
    assert not fixed["alpha"][:45].any()
    assert 0 < fixed["alpha"][50, 100] < 255
    assert fixed["alpha"][55, 100] == 255
    donor = fusion.pixels(torch.from_numpy(face[None])).requires_grad_()
    result = fusion.compose(donor, f, arm)
    out = fusion.quantize(result)[0]
    mask = fixed["alpha"]
    np.testing.assert_array_equal(x[mask == 0], out[mask == 0])
    assert out[50, 100, 1] > 70  # pad from skin, not the red background
    if arm == "B2":
        np.testing.assert_array_equal(out[..., 0], out[..., 1])
    result.mean().backward()
    assert torch.isfinite(donor.grad).all() and donor.grad.abs().sum() > 0


def test_shades_and_empty_support():
    x, face, inner, points, eyes, labels = sample()
    x[labels[0] == 6] = 23
    f, info = fusion.prepare(x, face, inner, points, eyes, labels)
    assert info["dark_lenses"] and not f["alpha"][labels[0] == 6].any()
    with pytest.raises(ValueError):
        fusion.prepare(x, face, inner, points, eyes, labels * 0)


def test_core_is_exact_even_with_extreme_source():
    x, y = torch.rand(2, 3, 30, 30), torch.rand(2, 3, 30, 30)
    m = torch.zeros(2, 1, 30, 30)
    m[..., 7:24, 7:24] = 0.5
    m[..., 9:22, 9:22] = 1
    result = fusion.three_band(x, y, m)
    assert torch.equal(result[..., 9:22, 9:22], y[..., 9:22, 9:22])
    assert torch.equal(result[..., :7, :], x[..., :7, :])


def test_run_paths():
    assert contract.name("bplus") == "bplus"
    for path in ("/tmp/path", "../history", ".", "a/../b", "b; touch x"):
        with pytest.raises(ValueError):
            contract.name(path)
    with pytest.raises(ValueError):
        contract.local(Path("../facial-recog-homework"))


def test_profile_not_clipped_by_projected_eye_distance():
    x, face, inner, points, eyes, labels = sample()
    inner[:] = 0
    inner[60:195, 135:195] = 255
    eyes[1, 0] = 112
    mask = fusion.prepare(x, face, inner, points, eyes, labels)[0]["alpha"]
    assert mask[72, 53] == 255
    labels[0, 5:30, 5:30] = 1
    assert not fusion.visible_face(labels[0], inner > 0)[10, 10]


def test_score_pairing_weights_and_detection():
    from scripts.portrait_val.anon.score import summarize
    from scripts.portrait_val.evaluate import MODELS

    n = 384
    orig = dict(
        probabilities=np.eye(7)[np.repeat((np.arange(n) % 7)[:, None], 5, 1)], au=np.zeros((n, 20))
    )
    y = orig["probabilities"].argmax(-1)
    d = dict(
        columns=np.array(["A", "B1"]),
        labels=np.arange(n) % 102,
        weights=np.full(n, 2604 / n),
        original_classes=y,
        pred_cls=np.stack([y, y], 1),
        cosine=np.zeros((n, 2)),
        top1_hit=np.zeros((n, 2), bool),
        top5_hit=np.zeros((n, 2), bool),
        au=np.zeros((n, 2, 20)),
    )
    d["pred_cls"][0, 1, 0] = 1
    a = dict(indices=np.arange(n), cosine=np.zeros(n), detected=n, attempted=n)
    b = dict(indices=np.arange(1, n), cosine=np.ones(n - 1), detected=n - 1, attempted=n)
    r = summarize(d, orig, [a, b])
    assert r["transitions"]["B1-A"]["all"]["lost"] == 1
    assert r["metrics"]["scratch"]["B1-A"]["mean"] == pytest.approx(-1 / n)
    assert r["metrics"]["mean_ecr"]["B1-A"]["mean"] == pytest.approx(-1 / (n * len(MODELS)))
    assert r["metrics"]["detected"]["B1"]["mean"] == pytest.approx(1 - 1 / n)
    assert r["metrics"]["realigned_tar"]["B1"]["mean"] == 1
