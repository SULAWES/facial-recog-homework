import pytest

from scripts.portrait_val.subset384 import decide_drafts


def test_first_is_fixed_even_if_screened_out_and_four_uses_only_drafts():
    rows = [
        dict(
            slot=i,
            corrected=False,
            valid=True,
            passed=i > 0,
            errors=[i] * 3,
            risk=0.99 - i * 0.01,
            png=f"9/{i}.png",
        )
        for i in range(4)
    ]
    assert decide_drafts(rows)["first"]["slot"] == 0
    assert decide_drafts(rows)["four"]["slot"] == 1
    with pytest.raises(ValueError):
        decide_drafts(rows[::-1])
    with pytest.raises(ValueError):
        decide_drafts(rows + [rows[0]])
    with pytest.raises(ValueError):
        decide_drafts([dict(rows[0], corrected=True), *rows[1:]])
    for r in rows:
        r["passed"] = False
    assert decide_drafts(rows)["four"] == dict(slot=3, status="privacy_fallback")
    for r in rows:
        del r["png"]
        r["valid"] = False
    assert all(c["slot"] is None for c in decide_drafts(rows).values())


def test_stratified_design_rejects_wrong_inverse_probabilities():
    import numpy as np

    from scripts.portrait_val.score384 import design

    sizes = [118, 474, 651, 1361]
    quotas = [57, 83, 96, 148]
    items = [dict(stratum=h, weight=sizes[h] / n) for h, n in enumerate(quotas) for _ in range(n)]
    sample = dict(stratum_sizes=sizes, quotas=quotas, items=items)
    strata, w = design(sample)
    np.testing.assert_allclose(np.bincount(strata, weights=w), sizes)
    items[1]["weight"] = 1
    with pytest.raises(AssertionError):
        design(sample)


def test_weighted_metrics_use_original_classes_and_full_denominators():
    import numpy as np

    from scripts.portrait_val.score384 import expression, interval, redetection

    y = np.array([0, *range(7)])
    pred = y.copy()
    pred[0] = 1
    w = np.array([3.0, *([1.0] * 7)])
    data = expression(y, pred, w)
    assert data["ecr"] == pytest.approx(0.7)
    assert data["macro_ecr"] == pytest.approx(6.25 / 7)
    assert (
        interval(np.array([1.0, 0.0, 0.0]), np.array([0, 1, 1]), np.array([2.0, 1.0, 1.0]))["mean"]
        == 0.5
    )
    d = dict(attempted=3, detected=2, indices=[0, 2], cosine=[0.5, 0.0], failures=[{}])
    assert redetection(d, np.array([2.0, 1.0, 1.0])) == pytest.approx(
        dict(detected=0.75, tar_detected=2 / 3, verified_over_all=0.5)
    )
    with pytest.raises(ValueError):
        redetection(dict(d, indices=[0, 0]), np.ones(3))


def test_four_candidate_export_keeps_indices_and_masks_incomplete_pairs():
    import numpy as np

    from scripts.portrait_val.evaluate import pilot

    rows = [
        dict(
            input="a.jpg",
            proxies=[5, 8, 3, 7],
            candidates=[dict(valid=i != 2, passed=i == 3) for i in range(4)],
        )
    ]
    packet = pilot(
        rows,
        dict(
            cosine=np.ones((1, 4)), top1_hit=np.ones((1, 4), bool), pred_cls=np.ones((1, 4, 5), int)
        ),
    )
    assert packet["proxy"].tolist() == [[5, 8, 3, 7]]
    assert packet["pred_cls"].shape == (1, 4, 5)
    assert packet["valid"].tolist() == [[True, True, False, True]]
    assert not packet["top1_hit"][0, 2]
