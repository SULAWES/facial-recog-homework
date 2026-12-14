from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from scripts.portrait_val import protocol
from scripts.portrait_val.anon import fusion, partners, plus, rim, votes


def traces(i):
    out = []
    for p in partners.partners(i):
        values = dict(
            z=[0] * 4,
            vote_js=0,
            vit_js=0,
            au=0,
            shape=0,
            gap=0.2,
            tracked=True,
            fallback=False,
            within_reference=True,
        )
        out.append(dict(proxy=p, independent=values, cost=partners.penalty(values)))
    return out


def test_independent_selection_is_fixed_and_rejects_trace_drift():
    for i in (0, 19, 2603):
        draw = partners.partners(i)
        assert len(draw) == len(set(draw)) == 16
        assert draw[:4] == protocol.draw(i)
        assert min(draw) >= 0 and max(draw) < 64
    items = traces(45)
    assert partners.choose(items, 45)["slot"] == 0
    items[0]["independent"]["tracked"] = False
    assert partners.choose(items, 45)["slot"] == 0
    items[0]["independent"]["vote_js"] = 0.5
    items[0]["cost"] = partners.penalty(items[0]["independent"])
    assert partners.choose(items, 45)["slot"] == 1
    items[1]["independent"]["z"] = [2] * 4
    with pytest.raises(ValueError, match="trace"):
        partners.choose(items, 45)
    items[1]["cost"] = partners.penalty(items[1]["independent"])
    assert partners.choose(items, 45)["slot"] == 2
    with pytest.raises(ValueError):
        partners.choose(items[::-1], 45)
    for t in items:
        t["independent"]["tracked"] = False
    assert partners.choose(items, 45)["slot"] == 2
    assert partners.choose(items, 45)["donor_landmarks"] == 0
    with pytest.raises(ValueError):
        partners.penalty(dict(items[0]["independent"], au=float("nan")))


def test_four_way_prefix_reuses_only_original_slots_and_keeps_tie_order():
    from scripts.portrait_val.anon import four

    items = traces(31)
    for j, t in enumerate(items):
        t.update(png=f"original/{j}.png", sha256=str(j))
        t["independent"]["z"] = [1 if j in (0, 1) else 0] * 4
        t["cost"] = partners.penalty(t["independent"])
    row = dict(index=1, full_index=31, proposals=items, choice=partners.choose(items, 31))
    assert four.pick(row)["slot"] == 2
    items[14]["independent"]["z"] = [-1] * 4
    items[14]["cost"] = partners.penalty(items[14]["independent"])
    with pytest.raises(ValueError, match="Original selection"):
        four.pick(row)
    row["choice"] = partners.choose(items, 31)
    assert row["choice"]["slot"] == 14
    ref = four.pick(row)
    assert (ref["slot"], ref["png"], ref["sha256"]) == (2, "original/2.png", "2")
    items[15]["cost"]["total"] = 200
    with pytest.raises(ValueError, match="trace"):
        four.pick(row)


def test_four_plan_requires_the_val_complement_and_precedes_scores(tmp_path, monkeypatch):
    from scripts.portrait_val.anon import contract, four

    monkeypatch.chdir(tmp_path)
    base = contract.BASE / "rest"
    base.mkdir(parents=True)
    fixed = dict(count=16, code={"partners.py": protocol.digest(partners.__file__)})
    good = dict(split="val", n=2220, arms=plus.REMAINING, prior="development", recipe=fixed)
    protocol.write(base / "plan.json", good)
    four.run("plan", "control", "rest")
    signed = protocol.read(contract.BASE / "control/plan.json")
    assert signed["slots"] == [0, 1, 2, 3]
    assert signed["plan"] == protocol.digest(base / "plan.json")
    with pytest.raises(FileExistsError):
        four.run("plan", "control", "rest")
    (base / "evaluation").mkdir()
    with pytest.raises(ValueError, match="before official"):
        four.run("plan", "late", "rest")
    other = contract.BASE / "dev"
    other.mkdir()
    protocol.write(other / "plan.json", dict(good, n=384, arms=plus.DEV))
    with pytest.raises(ValueError, match="complement"):
        four.run("plan", "different", "dev")


def test_donor_rim_does_not_touch_hair_eyewear_clothing_or_scene():
    inner = np.zeros((256, 256), np.uint8)
    inner[35:199, 50:200] = 255
    x = np.full((*inner.shape, 3), 120, np.uint8)
    y = np.full_like(x, [85, 140, 176])
    labels = np.zeros((2, 256, 256), int)
    labels[:, 28:200, 40:210] = 1
    labels[:, 200:242, 70:185] = 14
    labels[0, 222:, :] = 16
    labels[0, :62, :] = 17
    labels[0, 90:120, 72:179] = 6
    x[labels[0] == 6] = 20
    shape = np.full((478, 2), 130.0)
    five = np.array([[90.0, 100.0], [164.0, 100.0]])
    old = fusion.prepare(x, y, inner, shape, five, labels)[0]
    fixed, info = rim.edges(dict(five=five, inner=inner), labels, old)
    mask = fixed["alpha"]
    assert info["extra"] > 0 and (mask >= old["alpha"]).all()
    assert mask[193:202, 125].min() == 255
    assert np.all(np.diff(mask[200:235, 125].astype(int)) <= 0)
    assert not mask[np.isin(labels[0], [0, 6, 16, 17])].any()
    assert (labels[0][(mask > 0) & (old["alpha"] == 0)] == 14).all()
    cfg = {k: torch.from_numpy(v[None]) for k, v in fixed.items()}
    out = fusion.quantize(rim.blend(fusion.pixels(torch.from_numpy(y[None])), cfg))[0]
    np.testing.assert_array_equal(out[mask == 0], x[mask == 0])
    assert np.array_equal(out[..., 0], out[..., 2])


def test_profile_reanchors_without_unbounded_shifts():
    five = np.array([[88.0, 108.0], [168.0, 108.0], [128.0, 150.0]])
    pts = np.random.default_rng(1).normal(size=(478, 2)) * 20 + 128
    m, scale, shift = rim.alignment(five, five, pts, pts)
    assert shift == 0 and scale == pytest.approx(1.04)
    np.testing.assert_allclose(m[:, :2] @ five[:2].mean(0) + m[:, 2], five[:2].mean(0))
    side = five.copy()
    side[2, 0] = 50
    m, scale, shift = rim.alignment(five, side, pts, 2 * pts)
    assert -0.36 * 80 <= shift < 0 and scale <= 1.15
    assert np.linalg.det(cv2.invertAffineTransform(m)[:, :2]) > 0


def test_atomic_row_binds_files_and_all_proxies(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = Path("imgs")
    root.mkdir()
    row = dict(
        input="a",
        full_index=13,
        five=[[0, 0]] * 5,
        box=[0, 0, 256, 256],
        source_geometry_digest="g",
    )
    example = np.zeros((256, 256, 3), np.uint8)
    monkeypatch.setattr(plus.direct, "canvas", lambda _: (example, None, None))
    items = traces(13)
    meta = dict(
        proposals=items,
        choice=partners.choose(items, 13),
        render_seconds=0.1,
        render_peak=500,
        seconds=0.2,
        peak_bytes=600,
    )
    mask = np.zeros((256, 256), np.uint8)
    mask[55:244, 23:189] = 255
    ims = [np.broadcast_to((mask // 255 * j)[:, :, None], example.shape).copy() for j in range(16)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        data = ims, example, mask, meta
        plus.save_row(root, 0, row, "hash", data, pool)
        with pytest.raises(FileExistsError):
            plus.save_row(root, 0, row, "hash", data, pool)
    f = root / "0000"
    loaded = plus.verify_row(f, row, 0, "hash")
    assert loaded["Dplus"]["png"] == loaded["First"]["png"]
    (f / "15.png").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Fingerprint"):
        plus.verify_row(f, row, 0, "hash")


def test_remaining_is_ordered_val_complement():
    rows = [SimpleNamespace(path=f"image{j}") for j in range(2604)]
    subset = list(range(0, 768, 2))
    extra = plus.remaining_rows(rows, subset)
    assert len(extra) == 2220 and extra[0]["full_index"] == 1
    assert not set(subset).intersection(r["full_index"] for r in extra)
    with pytest.raises(ValueError):
        plus.remaining_rows(rows, subset[:-1])


def test_vote_model_is_nine_output_grayscale():
    net = votes.backbone()
    assert not net.training and not any(p.requires_grad for p in net.parameters())
    assert net.conv1.in_channels == 1 and net.fc.out_features == len(votes.CLASSES) == 9
    assert votes.CLASSES[-2:] == ["contempt", "unknown"]


def test_geometry_uses_projected_donor_before_compositing(monkeypatch):
    class Observed(Exception):
        pass

    candidate = np.full((256, 256, 3), 151, np.uint8)
    projection = np.zeros_like(candidate)

    def observe(_, image, *_args):
        assert image is projection
        raise Observed

    monkeypatch.setattr(partners, "landmarks", observe)
    stub = SimpleNamespace(references=(None,) * 4)
    with pytest.raises(Observed):
        partners.assess([candidate], [projection], [], dict(five=None), stub, None, None)


def test_budget_counts_and_same_proxy_policy():
    from scripts.portrait_val.anon.selection_report import summarize

    items = []
    for i in range(8):
        proposals = traces(i)
        for j, r in enumerate(proposals):
            p = r["independent"]
            p.update(z=[j * (1 + i) / 100] * 4, cosine=[j / 100] * 4)
            r.update(
                sha256=str(j),
                cost=partners.penalty(p),
                map_fallback=False,
                repair=[],
                scale=1,
                neck=2,
                extra=2,
                gain=1,
                rms=0.3,
            )
        items.append(
            dict(
                full_index=i,
                proposals=proposals,
                choice=partners.choose(proposals, i),
                A=dict(slot=1),
                Dfit=dict(sha256="1"),
                Dplus=dict(sha256="0"),
            )
        )
    values = dict(
        labels=np.arange(8), weights=np.ones(8), cosine=np.column_stack((np.arange(8), np.zeros(8)))
    )
    report = summarize(items, "Dfit", values, ["Dfit", "Dplus"])
    assert report["attempts"] == 128 and report["change"] == 8 and report["outside_four"] == 0
    assert report["delta_rho"] == pytest.approx(1)
    assert report["points"]["Dplus-Dfit"]["casia_donor"]["mean"] == pytest.approx(-0.01)
