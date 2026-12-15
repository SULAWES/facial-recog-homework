from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.portrait_val.anon import crossed, crossed_report, partners
from scripts.portrait_val.anon.motion import Adapter


def record(active, winner):
    entries = []
    for j, proxy in enumerate(partners.partners(93)):
        aux = dict(
            z=[-1 if j == winner else 0] * 4,
            vote_js=0.01,
            vit_js=0.01,
            au=0.02,
            shape=0.6,
            gap=0.12,
            tracked=True,
            fallback=False,
            within_reference=True,
        )
        entries.append(
            dict(
                proxy=proxy,
                map_fallback=False,
                scale=1.0,
                shift=0.0,
                matrix=[1, 0, j, 0, 1, 0],
                independent=aux,
                cost=partners.penalty(aux),
                rms=0.3 if active else 0,
                png=f"{active}/{j}.png",
                sha256=f"{active}/{j}",
                replay=dict(max=0, mean=0.0),
            )
        )
    return dict(
        input="image",
        A={"slot": 2},
        full_index=93,
        index=17,
        source_geometry_digest="fixed",
        five=[1],
        box=[],
        mask={"sha256": "same"},
        proposals=entries,
        choice=partners.choose(entries, 93),
        Dplus=dict(
            seconds=4 if active else 3,
            peak_bytes=8 if active else 9,
            png=entries[winner]["png"],
            sha256=entries[winner]["sha256"],
        ),
    )


def test_control_bypasses_only_delta_and_preserves_trained_state():
    model = Adapter(torch.zeros(245), torch.ones(245), torch.ones(21, 3), 8)
    with torch.no_grad():
        model.net[-1].bias.fill_(1)
    disabled = crossed.Disabled(model)
    x = torch.rand(8, 245)
    y = disabled(x)
    assert y.shape == (8, 21, 3)
    assert disabled.relative(y).shape == (8, 45)
    assert y.count_nonzero() == 0
    assert model(x).count_nonzero() == 8 * 45


def test_crossed_files_use_correct_renderer_and_winner():
    zero, learned = record(False, 11), record(True, 2)
    item = crossed.bridge(zero, learned)
    assert [item[k]["png"] for k in crossed.ARMS] == ["False/11.png", "False/2.png", "True/11.png"]
    assert item["AdaptGiven"]["seconds"] == 7 and item["ZeroGiven"]["peak_bytes"] == 9
    assert item["ZeroRank"]["seconds"] == 3
    equal = crossed.bridge(zero, record(True, 11))
    assert equal["ZeroRank"]["sha256"] == equal["ZeroGiven"]["sha256"]
    assert equal["AdaptGiven"]["sha256"] == "True/11"
    assert len(equal["replay"]) == 2


@pytest.mark.parametrize(
    "field", ["rms", "mask", "input", "cost", "matrix", "choice", "png", "replay"]
)
def test_crossed_control_rejects_tamper(field):
    zero, learned = record(False, 11), record(True, 2)
    if field in ("input", "mask"):
        zero[field] = {"sha256": "other"}
    elif field == "choice":
        learned["choice"]["slot"] = 0
    elif field == "png":
        learned["Dplus"]["png"] = "another.png"
    elif field == "cost":
        learned["proposals"][8]["cost"]["total"] = 1.0
    elif field == "replay":
        zero["proposals"][8]["replay"]["max"] = 128
    else:
        zero["proposals"][7][field] = 5
    with pytest.raises(ValueError):
        crossed.bridge(zero, learned)


def test_protocol_rejects_another_parent(monkeypatch):
    parent = dict(recipe={"model": "m", "auxiliary": "votes"}, n=2220)
    monkeypatch.setattr(crossed.c, "sealed", lambda *_: (parent, []))
    monkeypatch.setattr(crossed.plus, "plan_for", lambda *_: dict(parent, n=384))
    with pytest.raises(ValueError, match="development"):
        crossed.protocol("prior", [])


def test_effects_have_matching_two_paths_and_interaction():
    d = dict(ZeroRank=2, AdaptGiven=6, ZeroGiven=-1, Dplus=8)
    v = SimpleNamespace(**crossed_report.effects(d))
    assert v.total == 6
    assert v.switch_if_zero + v.render_at_learned == v.total
    assert v.render_at_zero + v.switch_if_learned == v.total
    assert v.interaction == v.switch_if_learned - v.switch_if_zero == 5


def test_equal_picks_check_hashes_and_report_repeatability():
    data = dict(
        png_sha256=np.array([["a", "a", "z", "z"], ["a", "b", "z", "w"]]),
        cosine=np.array([[0.3, 0.4, 0.2, 0.21]] * 2),
        top1_hit=np.zeros((2, 4), bool),
        pred_cls=np.zeros((2, 4, 5), int),
    )
    plan = dict(columns=[*crossed.ARMS, "Dplus"], threshold=0.35)
    rows = [dict(zero_slot=4, learned_slot=j) for j in (4, 9)]
    counts = crossed_report.same_images(data, plan, rows)
    assert counts["ZeroRank"]["n"] == counts["ZeroRank"]["fixed"] == 1
    assert counts["AdaptGiven"]["fixed"] == 0
    data["png_sha256"][0, 0] = "c"
    with pytest.raises(AssertionError):
        crossed_report.same_images(data, plan, rows)
