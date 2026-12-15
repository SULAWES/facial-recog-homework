import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from scripts.portrait_val.anon import partners
from scripts.portrait_val.dpp import eye_score, eye_stage, generate, rank, report


def trial(index=0, error=0.21, risk=0.1, gap=0, presence=1):
    e = dict(
        z=[0.1] * 4, au=0.008, shape=0.1, vote_js=0.005, vit_js=0.02, gap=0.1,
        fallback=False, tracked=True, within_reference=True,
    )
    m = dict(
        g=0.2, glint_z=risk, presence=presence, soft_js=0.006, error=error,
        seam=0.4, eye_gap=gap,
    )
    r = dict(proxy=index, independent=e, cost=partners.penalty(e), local=m, matrix=[1, 2])
    return dict(**r, scores=rank.independent_cost(r))


@pytest.mark.parametrize("count", [2, 4])
def test_refinement_preserves_all_frozen_gates(count):
    base = [trial(i) for i in range(16)]
    rng = np.random.default_rng(42)
    accepted = 0
    for _ in range(300):
        slot = rng.integers(count)
        extra = trial(slot, *rng.uniform([0, -1, 0, 0.65], [0.25, 1, 0.1, 1]))
        long = rank.corrected([*base, extra], slot)
        short = eye_stage.choose([*base[:count], extra], slot, count)
        assert short == (count if long == 16 else slot)
        accepted += int(short == count)
    assert 0 < accepted < 300
    with pytest.raises(ValueError, match="binding"):
        eye_stage.choose([*base[:count], trial(1)], 0, count)
    with pytest.raises(ValueError, match="budget"):
        eye_stage.choose(base[:count], 0, count)
    base[0] = trial(error=0.09)
    assert eye_stage.choose(base[:count], 0, count) == 0


def test_expanded_winner_uses_second_batch_and_correct_offset(monkeypatch):
    p = eye_stage.ScoutEye.__new__(eye_stage.ScoutEye)
    alpha = np.ones((2, 2))
    pixels = np.ones((2, 2, 3))
    drv = dict(coefficients=1)
    old = [trial(i) for i in range(4)]
    first = dict(proxy=torch.arange(4), exp=torch.ones(4, 21, 3))

    def run(*args):
        p.packs = [(None, None, [1, 2]), (drv, [first], [2, 0])]
        meta = dict(choices=dict(Scout=3), proposals=old, seconds=1.0)
        return [pixels] * 4, [pixels] * 4, [alpha] * 4, alpha, meta

    def residual(batch, proxy):
        assert batch["proxy"].tolist() == proxy.tolist() == [2, 0]
        return torch.arange(2).view(2, 1, 1).expand(-1, 21, 3).float()

    def extra(src, driver, payload, slot, image, workers):
        assert driver is drv and slot == 0
        assert payload[0][0] is first and payload[1][:, 0, 0].tolist() == [1, 0, 0, 0]
        return [pixels], [pixels], [alpha], alpha, [trial(3, error=0.03)]

    p.model = SimpleNamespace(residual=residual)
    p.engine = SimpleNamespace(proxy=lambda x: x)
    p.run, p.redecode, p.assess = run, extra, lambda *args: None
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 98)
    info = p.render(dict(src=pixels), 10, None, None)[-1]
    assert not p.packs and info["adapted"] == 5
    assert info["choices"] == dict(Scout=3, ScoutEye=4)


def test_atomic_extra_publication_and_parent_pixel_check(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    dest = Path("render")
    dest.mkdir()
    mask = np.zeros((256, 256), np.uint8)
    mask[10:240, 20:210] = 255
    a = np.repeat(mask[..., None], 3, axis=-1)
    b = a // 2
    old = dict(
        index=3, adapted=2, expanded=False, attempted=4, shortlist=[2, 0],
        mask=eye_stage.direct.save(Path("mask.png"), Image.fromarray(mask)),
        proposals=[trial(2), trial(0)], choices=dict(Scout=0),
        **{k: k for k in generate.FIELDS},
    )
    png = eye_stage.direct.save(Path("base.png"), Image.fromarray(a))
    old["Scout"] = png
    for item in old["proposals"]:
        item.update(png)
    meta = copy.deepcopy(old)
    meta.update(
        choices=dict(Scout=0, ScoutEye=2), mode="scout_eye", base_seconds=1.2, seconds=1.4,
        io_seconds=1.5, peak_bytes=8, adapted=3,
    )
    meta["proposals"].append(trial(2, error=0.03))
    eye_stage.save(dest, "abc", old, ([a, a, b], [a, a, b], [mask] * 3, mask, meta))
    checked = eye_stage.verify(dest / "0003", "abc", old)
    assert checked["ScoutEye"]["png"].endswith("0003/extra.png")
    assert checked["Scout"] == png
    with pytest.raises(AssertionError):
        eye_stage.check_parent(meta, old, [a, b, b], mask)
    with pytest.raises(ValueError, match="Corrupted"):
        eye_stage.verify(dest / "0003", "wrong", old)


def test_merge_uses_original_scout_not_the_adjacent_endpoint():
    source = dict(columns=np.array(["Dplus", "Fast", "Scout"]))
    for k in (*report.FIXED, "gallery", "threshold", "models", "full_index"):
        source[k] = np.arange(10)
    one = {}
    for k in report.OUT:
        source[k] = np.array([[0, 1, 2]] * 10)
        one[k] = np.ones((10, 1)) * 3
    joined, selected = eye_score.combine((source, [42, 14, 71]), one)
    assert selected == [42, 71]
    for k in report.OUT:
        assert joined[k][3].tolist() == [0, 2, 3]
    with pytest.raises(ValueError, match="Incomplete"):
        eye_score.combine((source, [42, 14, 71]), dict(one, au=np.ones((10, 2))))
