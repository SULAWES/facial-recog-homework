import numpy as np
import pytest

from scripts.portrait_val.dpp import robustness as r
from scripts.portrait_val.motion_metrics import Paired


def test_same_subject_joint_and_fixed_threshold_boundary():
    table = dict(
        threshold=r.report.TAU, cosine=np.array([0, r.report.TAU, 0, 0])[:, None],
        top1_hit=np.array([False, False, True, False])[:, None],
        pred_cls=np.array([1, 2, 2, 1])[:, None, None],
        original_classes=np.array([1, 2, 2, 0])[:, None],
    )
    expected = [[0, 1, 1], [1, 1, 0], [0, 1, 0], [0, 0, 0]]
    np.testing.assert_array_equal(r.outcomes(table, 0), expected)
    with pytest.raises(ValueError, match="threshold"):
        r.outcomes(dict(table, threshold=0.0), 0)


def test_joint_bands_use_the_same_draws_for_all_paired_deltas():
    ids = np.array([0, 0, 0, 1, 2, 2])
    old = np.zeros((6, 3), bool)
    old[[3, 4], 2] = True
    a = np.zeros_like(old)
    a[[0, 1, 2, 4], 2] = True
    b = old.copy()
    b[[3, 4, 5], 0] = True
    b[[0, 5], 2] = True
    data = dict(Dplus=old, A=a, B=b)
    rows = list(r.comparisons(data, ids, ("A", "B")))
    assert len(rows) == 6
    t = next(row for row in rows if row[:2] == ["A", "joint"])
    assert t[2] == 2 and t[3] == pytest.approx(2 / 6)
    assert t[-3:] == [1, 1, 1]
    boot = Paired(ids, np.ones(len(ids)))
    weights = np.eye(3)[boot.draw].sum(1)[:, ids]
    delta = np.stack([(x.astype(float) - old) for x in (a, b)])
    sample = np.einsum("ri,kij->kjr", weights, delta) / weights.sum(1)
    deviations = np.abs(sample - delta.mean(1)[:, :, None])
    per = np.percentile(deviations[:, 2].max(0), 95)
    all_metrics = np.percentile(deviations.max((0, 1)), 95)
    np.testing.assert_allclose(t[4:6], np.percentile(sample[0, 2], [2.5, 97.5]))
    np.testing.assert_allclose(t[6:10], t[3] + np.array([-per, per, -all_metrics, all_metrics]))
    assert all(v[7] <= v[9] for v in rows)
    # Duplicating a perfectly correlated arm must not change the thresholds.
    data["C"] = a
    copied = list(r.comparisons(data, ids, ("A", "B", "C")))
    assert copied[:len(rows)] == rows


def test_dependent_controls_and_partial_cases_are_rejected():
    labels = np.array([1, 1, 2])
    base = np.zeros((3, 3), bool)
    for arms in (("Same",), ("FixedSame",), ("Dplus",), ("A", "A"), ()):
        with pytest.raises(ValueError, match="runnable"):
            list(r.comparisons({}, labels, arms))
    for invalid in (base[:2], base.astype(int), base[:, 1:]):
        with pytest.raises(ValueError, match="binary"):
            list(r.comparisons({"Dplus": base, "A": invalid}, labels, ("A",)))


def test_collection_checks_both_sealed_halves_and_overlapping_arms(monkeypatch):
    groups = {
        "dpp": [*r.rank.REFINED, "Fast", "Scout"],
        "dpp_route": ["Legacy", "Scout", "ScoutOld", "Cascade", "Union"],
        "dpp_eye": ["Scout", "ScoutEye"], "dpp_fixed": r.rank.STANDARD, "dpp_draw": ["Draw16"],
    }
    panels = {}
    for tag, (early, late) in (*r.surface.PANELS, *r.surface.FOLLOWUP):
        names = ["Dplus", *groups[tag]]
        for k, ix in ((early, np.arange(384)), (late, np.arange(384, 2604))):
            shape = (len(ix), len(names))
            panels[k] = dict(
                columns=np.array(names), labels=ix % 105, paths=ix, full_index=ix,
                threshold=r.report.TAU, top1_hit=np.zeros(shape, bool), cosine=np.zeros(shape),
                pred_cls=np.zeros((*shape, 1), int), original_classes=np.zeros((len(ix), 1), int),
                png_sha256=np.tile(names, (len(ix), 1)),
            )
    monkeypatch.setattr(r, "digest", lambda path: "test")
    monkeypatch.setattr(r.report, "verified", lambda key: (panels[key], None))
    events, ids, signatures = r.collect()
    assert len(events) == 19 and len(ids) == 2604 and len(signatures) == 10
    assert events["FixedLegacy"][:, 2].all()
    draw = panels["dpp_draw_full"]
    draw["png_sha256"][1, 0] = "wrong"
    with pytest.raises(AssertionError):
        r.collect()
    draw["png_sha256"][1, 0] = "Dplus"
    panels["dpp_eye_dev"]["top1_hit"][0, 1] = True
    with pytest.raises(AssertionError):
        r.collect()
