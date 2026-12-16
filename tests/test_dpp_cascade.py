from types import SimpleNamespace

import numpy as np
import pytest

from scripts.portrait_val.anon import partners
from scripts.portrait_val.dpp import cascade, cascade_score, cascade_time, generate, rank, report


def proposal(i, z, glint=0):
    e = dict(
        z=[z] * 4, au=0, shape=0, vote_js=0, vit_js=0, gap=0, fallback=False, tracked=True,
    )
    v = dict(
        proxy=i, png=str(i), sha256=str(i), layer={}, mix={}, cost=partners.penalty(e),
        independent=e, local=dict(
            glint_z=glint, presence=1, soft_js=0, error=0, seam=0, eye_gap=0, g=0,
        ),
    )
    return dict(**v, scores=rank.independent_cost(v))


def panels(risk, n=2):
    fields = dict.fromkeys(generate.FIELDS, 1)
    fields.update(index=0, mask={"sha256": "hash"})
    a = [proposal(i, risk + i) for i in range(n)]
    b = [proposal(i, i - 1) for i in range(16)] + [proposal(0, -10)]
    return (dict(**fields, proposals=a, choices={"Scout": 0}, expanded=n == 4),
            dict(**fields, proposals=b, choices={"Legacy": 0}))


def test_archive_order_optional_retries_and_expansion_cost():
    low, high = [cascade.select(*panels(r, n)) for r, n in ((0, 2), (0.84, 4))]
    assert low["choices"] == dict(Scout=0, ScoutOld=0, Cascade=0, Legacy=2, Union=2)
    assert high["choices"] == dict(Scout=0, ScoutOld=0, Cascade=4, Legacy=4, Union=4)
    assert len(high["proposals"]) == 20
    table = cascade.totals([low, high])
    assert table["ScoutOld"]["attempts"] == 12 and table["ScoutOld"]["adapted"] == 6
    assert table["Cascade"]["second_stage"] == table["Cascade"]["second_won"] == 1
    assert table["Cascade"]["attempts"] == 28 and table["Cascade"]["duplicate_proxies"] == 4
    assert table["Union"]["attempts"] == 44 and table["Union"]["adapted"] == 38
    low["choices"]["Cascade"] = 2
    with pytest.raises(ValueError, match="non-rendered"):
        cascade.totals([low])


def test_extra_only_on_independent_guard_and_no_optimistic_ties():
    s, large = panels(-1)
    assert cascade.select(s, large)["choices"]["Union"] == 0
    assert cascade.request([proposal(0, 0, 3), proposal(1, 0.3)]) == (0, True)
    assert cascade.request([proposal(0, 0.81, -3), proposal(1, 2)]) == (0, True)
    large["mask"] = {"sha256": "bad"}
    with pytest.raises(ValueError, match="mismatch"):
        cascade.select(s, large)
    with pytest.raises(ValueError, match="budget"):
        cascade.combine(s["proposals"], 0, large["proposals"])


@pytest.mark.parametrize(("risk", "requests"), [(0.1, False), (1, True)])
def test_real_renderer_does_not_peek_at_optional_candidates(risk, requests):
    s, big = panels(risk)
    big["proposals"] = big["proposals"][:16]
    result = cascade.select(s, big)
    calls = []

    def run(src, index, mode, detector, workers):
        calls.append(mode)
        return None, None, None, np.ones(2), s if mode == "scout" else big

    for arm in cascade.NEW:
        calls.clear()
        _, slot = cascade_time.render(SimpleNamespace(run=run), {}, 0, arm, None, None)
        extra = arm == "Union" or (arm == "Cascade" and requests)
        assert calls == ["scout"] + ["standard"] * int(extra)
        assert slot == result["choices"][arm]


def test_attach_controls_in_declared_order_and_reject_short_tables():
    p = {k: None for k in (*report.CONSTANTS, *report.FIXED, "full_index")}
    p.update(columns=np.array(["Dplus", "Scout", "Legacy"]), paths=["a", "b"])
    p.update({k: np.array([[1, 2, 3]] * 2) for k in report.OUT})
    new = {k: np.array([[4, 5, 6]] * 2) for k in report.OUT}
    primary = p, [10, 20, 30]
    joint, det = cascade_score.join(primary, new)
    assert det == [10, 30, 20]
    np.testing.assert_array_equal(joint["cosine"][1], [1, 3, 2, 4, 5, 6])
    new["cosine"] = np.zeros((1, 3))
    with pytest.raises(ValueError, match="Missing"):
        cascade_score.join(primary, new)


def test_timed_extension_requires_prior_seal_and_preserves_order(monkeypatch):
    rows = [dict(input=f"row-{i}", full_index=2603 - i) for i in range(2604)]
    dev = dict(n=384, prior=None, recipe="same")
    more = dict(n=2220, prior="dev", prior_sha="dev-sha", recipe="same")
    data = {"dev": (dev, rows[:384]), "more": (more, rows[384:])}
    monkeypatch.setattr(cascade_time, "digest", lambda p: p.parent.name + "-sha")
    monkeypatch.setattr(cascade, "reopen", lambda key: data[key])
    refs, stamps = cascade_time.references(rows, "dev", None)
    assert refs == rows[:384] and stamps == {"dev": "dev-sha"}
    refs, stamps = cascade_time.references(rows, "dev", "more")
    assert refs == rows and stamps == {"dev": "dev-sha", "more": "more-sha"}
    for key in ("prior_sha", "prior", "recipe", "n"):
        data["more"] = (dict(more, **{key: "invalid"}), rows[384:])
        with pytest.raises(ValueError, match="parent"):
            cascade_time.references(rows, "dev", "more")
    data["more"] = (more, rows[384:][::-1])
    with pytest.raises(ValueError, match="order"):
        cascade_time.references(rows, "dev", "more")


@pytest.mark.parametrize("profile", ["combined", "scout", "compact"])
def test_memory_profile_keeps_the_frozen_decoder_and_expected_arms(monkeypatch, profile):
    raw, small = object(), object()
    lp = SimpleNamespace(decoder=raw)
    pipe = SimpleNamespace(engine=SimpleNamespace(lp=lp))

    def wrap(p):
        p.engine.lp.decoder = SimpleNamespace(module=raw, entries={})
        return {"vit": small, "decoder": p.engine.lp.decoder}

    monkeypatch.setattr(cascade_time.graph_latency, "accelerate", wrap)
    active = cascade_time.install_graphs(pipe, profile)
    assert active["vit"] is small
    if profile == "compact":
        assert "decoder" not in active and lp.decoder is raw
    else:
        assert lp.decoder is active["decoder"] and lp.decoder.module is raw
    expected = ("ScoutOld",) if profile == "scout" else cascade.NEW
    assert cascade_time.PROFILES[profile] == expected
    with pytest.raises(ValueError, match="Unknown"):
        cascade_time.install_graphs(pipe, "unlisted")
    if profile != "compact":
        lp.decoder.entries["recorded"] = True
        monkeypatch.setattr(cascade_time.graph_latency, "accelerate", lambda p: active)
        with pytest.raises(ValueError, match="unrecorded"):
            cascade_time.install_graphs(pipe, "compact")
