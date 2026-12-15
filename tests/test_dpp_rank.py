import copy

import numpy as np
import pytest

from scripts.portrait_val.anon import partners
from scripts.portrait_val.dpp import bank, generate, latency, pipeline, rank


def example(proxy, glint=0.0, gap=0.0, track=True):
    e = dict(
        z=[0] * 4, au=0.008, shape=0.1, vote_js=0.005, vit_js=0.02, gap=0.1,
        fallback=False, tracked=track, within_reference=True,
    )
    m = dict(
        g=0.2, glint_z=glint, presence=1, soft_js=0.006, error=0.21, seam=0.4, eye_gap=gap
    )
    r = dict(proxy=proxy, independent=e, cost=partners.penalty(e), local=m)
    return dict(**r, scores=rank.independent_cost(r))


def initial(proxy, risk):
    m = dict(
        casia_z=risk, glint_z=0, au=0.01, local=0.16, vit_js=0.03, vote_js=0.04,
        gap=0.03, eye_gap=0.0, presence=1, fallback=False,
    )
    row = dict(proxy=proxy, measure=m)
    return dict(**row, cost=rank.draft_cost(row))


def test_same_is_independent_control_legacy_replays_old_policy():
    draw = partners.partners(29)
    items = [example(i) for i in draw]
    items[0] = example(draw[0], glint=3.0)
    items[1] = example(draw[1], gap=0.6)
    items[2] = example(draw[2], track=False)
    row = dict(
        mode="standard", proposals=items, expanded=False, drafts=[], shortlist=[], prior=[]
    )
    a = rank.replay(row, 29, draw[7])
    b = rank.replay(row, 29, draw[11])
    assert a.pop("Same") == 7 and b.pop("Same") == 11
    assert a == b == {"Legacy": 0, "Balanced": 3, "Expression": 3, "Private": 3}
    assert all(rank.extend(t) for t in items[:3])
    assert not rank.extend(items[3])
    assert rank.best(items, "Legacy") == partners.choose(items, 29)["slot"]
    items[3]["scores"]["Balanced"] = -10
    with pytest.raises(ValueError, match="changed"):
        rank.replay(row, 29, draw[7])


def test_one_more_decode_cannot_change_the_proxy_or_the_original_panel():
    draw = partners.partners(3)
    proposals = [dict(example(k), matrix=[0, 1]) for k in draw]
    trace = dict(mode="refined", proposals=proposals, drafts=[], shortlist=[], prior=[],
                 expanded=False)
    with pytest.raises(ValueError, match="budget"):
        rank.replay(trace, 3, draw[2])
    new = copy.deepcopy(proposals[0])
    proposals.append(new)
    new["local"]["error"] = 0.09
    new["scores"] = rank.independent_cost(new)
    result = rank.replay(trace, 3, draw[2])
    assert result["Refined"] == 16 and result["Balanced"] == 0 and result["Same"] == 2
    new["local"]["glint_z"] += 1
    new["scores"] = rank.independent_cost(new)
    assert rank.replay(trace, 3, draw[2])["Refined"] == 0
    new["matrix"] = [1, 0]
    with pytest.raises(ValueError, match="binding"):
        rank.replay(trace, 3, draw[2])
    del proposals[-1]
    proposals[0]["local"]["error"] = 0.03
    proposals[0]["scores"] = rank.independent_cost(proposals[0])
    assert rank.replay(trace, 3, draw[2])["Refined"] == 0
    trace.update(seconds=2, peak_bytes=3, standard=dict(seconds=1, peak_bytes=2))
    proposals[0].update(png="winner.png", sha256="x")
    assert generate.selected(trace, 0, "Refined")["seconds"] == 2
    assert generate.selected(trace, 0, "Balanced")["seconds"] == 1


@pytest.mark.parametrize("expanded", [True, False])
@pytest.mark.parametrize(("mode", "key"), [("fast", "Fast"), ("scout", "Scout")])
def test_fast_budget_and_replay(expanded, mode, key):
    gen = np.random.default_rng(18)
    vectors = gen.normal(size=(64, 3, 512)).astype("f")
    vectors /= np.linalg.norm(vectors, axis=2, keepdims=True)
    data = dict(identity=vectors, canonical=gen.normal(size=(64, 63)).astype("f"))
    pre, risk = bank.shortlist(data, vectors[0], 8)
    assert pre == rank.ordered(data, risk)
    if mode == "scout":
        risk = rank.blend_prior(risk, gen.normal(size=(64, 3)))
        assert pre != rank.ordered(data, risk)
        pre = rank.ordered(data, risk)
    n = 8 if expanded else 4
    drafts = [initial(p, -j) for j, p in enumerate(pre[:n])]
    proposals = [example(pre[j], glint=3.0 * expanded) for j in (3, 2)]
    if expanded:
        proposals += [example(pre[j]) for j in (7, 6)]
    trace = dict(
        mode=mode, expanded=expanded, proposals=proposals, drafts=drafts, shortlist=pre,
        prior=risk.tolist(), choices={key: 2 if expanded else 0},
    )
    assert rank.replay(trace, 1, 15, data) == trace["choices"]
    generate.bind(trace, {"choice": {"proxy": 10}, "full_index": 5})
    for bad in ("expanded", "shortlist", "drafts", "proposals", "prior"):
        altered = copy.deepcopy(trace)
        if bad == "expanded":
            altered[bad] = not expanded
        elif bad == "drafts":
            altered[bad][0]["cost"] += 0.1
        elif bad == "prior":
            altered[bad][pre[-1]] = -1e3
        else:
            altered[bad].reverse()
        with pytest.raises(ValueError):
            rank.replay(altered, 0, 1, data)


def test_blend_prior_without_between_subject_adjustments():
    raw = np.linspace(-2, 2, 64)
    const = np.ones((64, 3))
    np.testing.assert_allclose(rank.blend_prior(raw, const), 0.35 * raw)
    low_variance = np.zeros_like(const)
    low_variance[0] = [0.001, 0.002, 0.003]
    costs = rank.blend_prior(np.zeros(64), low_variance)
    assert 0 < costs[0] < 0.01 and abs(costs.mean()) < 1e-10
    np.testing.assert_allclose(rank.blend_prior(np.zeros(64), low_variance + const), costs)
    with pytest.raises(ValueError):
        rank.blend_prior(raw[1:], const)
    const[47] = np.nan
    with pytest.raises(ValueError):
        rank.blend_prior(raw, const)


def test_rounded_eye_gap_is_not_an_occlusion_penalty():
    support = np.array([[255, 255], [0, 0]], np.uint8)
    detail = np.array([[0, 255], [0, 0]], np.uint8)
    eyes = [support == 255, support == 0]
    values = pipeline.eye_detail(eyes, dict(alpha=support, mix=detail))
    assert values == [dict(visible=2, filled=1, gap=0.5), dict(visible=0, filled=0, gap=0)]
    prob = np.eye(9)
    assert np.isfinite(rank.vote_error(prob)).all()
    np.testing.assert_allclose(rank.softened(prob).sum(1), 1)


def test_no_historical_input_to_pipeline(monkeypatch):
    row = {k: 0 for k in generate.FIELDS}
    row.update(A={"proxy": 2}, proposals=[example(4)], choice={"proxy": 4})

    def stub(item):
        assert set(item) == set(generate.FIELDS) | {"A"}
        assert item["A"] == {"proxy": 0}
        return {"proxy": 0, "sample": 1}

    monkeypatch.setattr(generate.render, "source", stub)
    assert generate.source(row) == {"sample": 1}


def test_report_actual_budget_including_doubled_attempts():
    common = dict(
        peak_bytes=5 * 2**20, same_slot=True, same_result=True, same_candidates=2,
    )
    records = [
        dict(**common, ms=700, io_ms=710, attempted=4, adapted=2, expanded=False),
        dict(**common, ms=1300, io_ms=1310, attempted=8, adapted=4, expanded=True),
    ]
    summary = latency.stats(records)
    assert summary["model"] == dict(mean_ms=1000, p50_ms=1000, p95_ms=1270)
    assert summary["fallback"] == 0.5 and summary["peak_mib"] == 5
    assert summary["attempted"] == 6 and summary["adapted"] == 3
    assert summary["with_io"]["mean_ms"] == 1010
    with pytest.raises(ValueError):
        latency.stats([])
