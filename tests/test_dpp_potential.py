import numpy as np
import pytest

from scripts.portrait_val.dpp import potential


def test_padded_slots_never_contribute_to_a_ceiling_or_to_exposure():
    labels = np.arange(7)
    y = labels.copy()
    valid = np.ones((7, 4), bool)
    valid[:5, 2:] = False
    match = np.ones_like(valid)
    match[:6, :2] = False
    hit = np.zeros_like(valid)
    hit[:5, :2] = True
    cosine = np.zeros_like(valid, float)
    cosine[:5, :2] = 1
    selected = np.array([0] * 5 + [2, 0])
    initial = np.zeros(7, int)

    def audit():
        return potential.summary(
            labels, y, np.repeat(match[:, :, None], 5, axis=2), match, cosine, hit,
            valid, selected, initial,
        )

    r = audit()
    assert r["proposals"] == 18
    for k in ("ecr", "macro", "joint", "safe", "mean_peak_5"):
        assert r["metrics"][k]["mean"] == pytest.approx(2 / 7)
    assert r["metrics"]["tar_min"]["mean"] == pytest.approx(5 / 7)
    assert r["expansion"]["joint"]["expanded"]["became_true"] == 1
    assert r["expansion"]["joint"]["change"]["mean"] == pytest.approx(1 / 7)
    selected[0] = 2
    with pytest.raises(ValueError, match="Unattempted"):
        audit()
    selected[0] = 1
    with pytest.raises(ValueError, match="first-pair"):
        audit()


def test_matching_motion_and_identity_must_come_from_one_actual_slot():
    def candidate(local, risk=1.0, expression=1.0, gap=0.0):
        return dict(
            local=dict(error=local, presence=1, eye_gap=gap),
            independent=dict(au=0.1, tracked=True, fallback=False),
            scores=dict(risk=risk, expression=expression),
        )

    baseline = candidate(1.0)
    rows = [
        [baseline, candidate(0.5), candidate(2.0), {}],
        [baseline, candidate(0.5, 2), candidate(0.8, 1, 2), {}],
        [baseline, candidate(0.5, gap=0.6), {}, {}],
        [baseline, candidate(0.5), {}, {}],
    ]
    match = np.ones((4, 4), bool)
    match[:3, 0] = False
    error = np.ones(match.shape)
    error[0, 1] = 1.1
    error[:, 3] = np.nan
    vals = potential.missed_actions(
        np.array([0, 1, 1, 6]), match, np.ones_like(match), error, rows, np.zeros(4, int)
    )
    assert vals["all"] == dict(
        available=3, pyfeat=3, local=3, both=2, usable=1, with_libreface=1,
        with_risk=1, with_expression=1, with_both_scores=0,
    )
    assert vals["angry"]["both"] == 0
    assert vals["surprise"]["available"] == 0


def test_contrast_weights_images_not_numbers_of_candidate_pairs():
    yes = np.array([[1, 1, 0, 0], [1, 0, 0, 0], [1, 1, 1, 1]], bool)
    valid = np.ones_like(yes)
    valid[1, 2:] = False
    cost = np.array([[0, 0, 1, 1], [1, 0, np.nan, np.nan], [9] * 4])
    groups = dict(all=np.ones(3, bool), last=np.arange(3) == 2)
    data = dict(cost=cost, constant=np.ones_like(cost))
    boot = potential.Paired(np.arange(3), np.ones(3))
    results = potential.contrast(yes, valid, data, groups, boot)
    assert results["all"]["pairs"] == 5 and results["all"]["images"] == 2
    for v in results["all"]["rates"].values():
        assert v["mean"] == 0.5
    assert results["last"]["rates"]["cost"]["mean"] is None
    cost[0, 0] = np.nan
    with pytest.raises(ValueError, match="Unaligned"):
        potential.contrast(yes, valid, data, groups, boot)


def test_no_per_slot_answers_or_unattempted_scores_in_concordance():
    def make(value):
        return dict(
            local=dict(g=0.65, error=value, glint_z=value),
            independent=dict(vit_js=value, vote_js=value, au=value),
            scores=dict(risk=value, expression=value, Balanced=value, Legacy=value),
            cost=dict(privacy=value),
        )

    slots = [[make(1), make(0), {}, {}]]
    valid = np.array([[1, 1, 0, 0]], bool)
    status = np.array([[0, 1, 1, 1]], bool)
    args = (np.array(["group"]), np.array([0]), valid, status, status, slots)
    result = potential.discrimination(*args)
    for v in result.values():
        assert v["high"]["pairs"] == 1
        assert set(v["all"]) == {"images", "pairs", "rates"}
        assert v["all"]["rates"]["Legacy"]["mean"] == 1
    slots[0][1]["local"]["g"] = 0.15
    with pytest.raises(AssertionError):
        potential.discrimination(*args)


def test_bounded_prediction_preserves_flat_order_source_and_padding(monkeypatch):
    rows, width = 157, 5
    seen = []
    original = dict(labels=np.arange(rows))
    gallery = np.arange(4)
    valid = np.arange(rows * width).reshape(rows, width) % 3 != 0
    inputs = [
        dict(box=i, five=i, candidates=[
            {"png": i * width + j} if v else {} for j, v in enumerate(row)
        ]) for i, row in enumerate(valid)
    ]

    def predict(records, reference, **kw):
        nums = np.array([obj["candidates"][0]["png"] for obj in records])
        seen.append(len(nums))
        np.testing.assert_array_equal(nums // width, reference["labels"])
        np.testing.assert_array_equal(nums // width, [obj["five"] for obj in records])
        return dict(top1_hit=(nums % 2 == 0)[:, None], pred_cls=nums[:, None, None],
                    cosine=nums[:, None], au=nums[:, None, None]), None, gallery

    monkeypatch.setattr(potential, "predictions", predict)
    out = potential.bounded(inputs, original, gallery, valid, size=256)
    assert seen == [256, 256, int(valid.sum()) - 512]
    np.testing.assert_array_equal(out["cosine"][valid], np.flatnonzero(valid))
    np.testing.assert_array_equal(out["pred_cls"][..., 0], out["cosine"])
    assert not out["top1_hit"][~valid].any()
    with pytest.raises(ValueError, match="batches"):
        potential.bounded(inputs, original, gallery, valid, size=254)
    with pytest.raises(AssertionError):
        potential.bounded(inputs, original, gallery, ~valid, size=256)


def test_gallery_checked_across_both_sealed_cohorts(monkeypatch):
    checks = []
    monkeypatch.setattr(potential, "check", lambda p, sig: checks.append(sig))
    samples = {name: np.eye(2) for name in ("dev", "more")}
    monkeypatch.setattr(
        potential.report, "verified", lambda key: ({"gallery": samples[key]}, [])
    )
    seals = dict(dev="a", more="b")
    np.testing.assert_array_equal(potential.shared_gallery(seals), np.eye(2))
    assert checks == ["a", "b"]
    samples["more"][0, 0] = -1
    with pytest.raises(AssertionError):
        potential.shared_gallery(seals)
    with pytest.raises(ValueError, match="both"):
        potential.shared_gallery({"dev": "a"})
