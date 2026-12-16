import numpy as np
import pytest

from scripts.portrait_val.anon import partners
from scripts.portrait_val.dpp import draw16, draw16_score, draw16_time, rank, report


def test_original_draw_and_diversity():
    rng = np.random.default_rng(10)
    canonical = rng.normal(size=(64, 63))
    vectors = rng.normal(size=(64, 3, 512))
    vectors /= np.linalg.norm(vectors, axis=2, keepdims=True)
    bank = dict(canonical=canonical, identity=vectors)
    for i in (0, 12, 2603):
        pool = partners.partners(i)
        prior = rng.normal(size=64)
        outside = np.setdiff1d(np.arange(64), pool)
        prior[outside] = -100
        masked = draw16.restrict(prior, i)
        assert np.min(prior) == -100
        assert np.max(masked[pool]) < np.min(masked[outside])
        np.testing.assert_array_equal(masked[pool], prior[pool])
        assert set(rank.ordered(bank, masked, 16)) == set(pool)
    for a in ([0] * 16, [np.nan] * 64):
        with pytest.raises(ValueError, match="prior"):
            draw16.restrict(a, 0)


def test_keep_masked_scout_budget_then_rank_finished_images():
    pool = partners.partners(0)

    def proposal(i, z):
        e = dict(z=[z] * 4, gap=0, fallback=False, tracked=True,
                 au=0, shape=0, vote_js=0, vit_js=0)
        x = dict(glint_z=0, presence=1, soft_js=0, error=0, seam=0, eye_gap=0, g=0)
        r = dict(proxy=i, png=str(i), sha256=str(i), local=x, independent=e,
                 cost=partners.penalty(e))
        return dict(**r, scores=rank.independent_cost(r))

    prior = np.arange(64)
    t = dict(
        full_index=0, prior=draw16.restrict(prior, 0), unrestricted=prior, mode="scout",
        shortlist=pool[:8], seconds=1, peak_bytes=1, choices={"Scout": 0}, Scout={},
        proposals=[proposal(pool[0], 1), proposal(pool[1], 0)],
    )
    record = draw16.choose(t)
    assert record["choices"] == {"Draw16": 1} and record["scout_slot"] == 0
    assert record["Draw16"]["png"] == str(pool[1]) and "Scout" not in record
    assert t["choices"] == {"Scout": 0}
    t["prior"][0] += 0.01
    with pytest.raises(ValueError, match="Unmatched"):
        draw16.choose(t)


def test_preregistered_gate_strict_at_eight_percent():
    assert draw16_score.gate(7, 0.079999)
    assert not draw16_score.gate(7, 0.08)
    assert not draw16_score.gate(6, 0.01)
    with pytest.raises(ValueError):
        draw16_score.gate(7, np.nan)


def test_previously_scored_arm_is_matched_exactly():
    fixed = {k: np.arange(2) for k in (*report.FIXED, *report.CONSTANTS, "full_index")}
    left = dict(fixed, columns=np.array(["Dplus", "Scout", "ScoutOld"]))
    right = dict(fixed, columns=np.array(["Dplus", "Draw16"]))
    left.update({k: np.array([[1, 2, 3], [5, 6, 7]]) for k in report.OUT})
    right.update({k: np.array([[1, 4], [5, 8]]) for k in report.OUT})
    args = (left, [10, 20, 30]), (right, [10, 40])
    panel, det = draw16_score.reference_pair(*args)
    assert det == [10, 30, 40]
    np.testing.assert_array_equal(panel["cosine"], [[1, 3, 4], [5, 7, 8]])
    right["cosine"][1, 0] = 99
    with pytest.raises(AssertionError):
        draw16_score.reference_pair(*args)


def test_file_replay_checks_both_stage_choices():
    ref = {"choices": {"Draw16": 1}, "scout_slot": 1}
    actual = ({"choices": {"Scout": 0}},)
    with pytest.raises(ValueError, match="choice"):
        draw16_time.compare(None, [actual], 1, None, ref, None)
    with pytest.raises(ValueError, match="choice"):
        draw16_time.compare(None, [actual], 0, None, ref, None)
