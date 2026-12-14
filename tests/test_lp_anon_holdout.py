import numpy as np
import pytest

from scripts.portrait_val.anon import holdout, score


def test_holdout_crosscheck_historical_intervals_and_masked_detection():
    rng = np.random.default_rng(86)
    n = 384
    y = rng.integers(7, size=(n, 5))
    orig = dict(probabilities=np.eye(7)[y], au=rng.random((n, 20), dtype="f"))
    d = dict(
        paths=np.arange(n).astype(str),
        columns=np.array(["A", "Dplus"]),
        labels=np.arange(n) % 102,
        original_classes=y,
        original_au=orig["au"],
        pred_cls=rng.integers(7, size=(n, 2, 5)),
        cosine=rng.uniform(-0.2, 0.8, (n, 2)),
        top1_hit=rng.random((n, 2)) < 0.10,
        top5_hit=rng.random((n, 2)) < 0.25,
        weights=np.repeat([118 / 57, 474 / 83, 651 / 96, 1361 / 148], [57, 83, 96, 148]),
        au=rng.random((n, 2, 20), dtype="f"),
    )
    d["top5_hit"] |= d["top1_hit"]
    records = [
        dict(
            indices=np.arange(i, n),
            cosine=rng.random(n - i),
            attempted=n,
            detected=n - i,
            failures=[{}] * i,
        )
        for i in (0, 3)
    ]
    earlier = score.summarize(d, orig, records)
    same = holdout.summarize(holdout.pack(d, records), d["columns"].tolist())
    for key in earlier:
        assert earlier[key] == same[key]
    assert same["detected"] == [384, 381]
    assert len(same["metrics"]) == 22
    with pytest.raises(ValueError):
        holdout.alignments(n, dict(records[0], indices=np.zeros(n)))


def test_val_census_exact_union_original_order_and_no_design_weights():
    ix = np.arange(0, 1152, 3)
    more = np.setdiff1d(np.arange(2604), ix)

    def part(indices):
        return dict(
            weights=np.full(len(indices), 7),
            paths=indices.astype(str),
            pred_cls=np.stack((indices, indices + 1), axis=1),
        )

    both = holdout.census(part(ix), part(more), ix, more)
    np.testing.assert_array_equal(both["paths"], np.arange(2604).astype(str))
    np.testing.assert_array_equal(both["weights"], np.ones(2604))
    np.testing.assert_array_equal(both["pred_cls"][:, 0], np.arange(2604))
    more[0] = ix[-1]
    with pytest.raises(AssertionError):
        holdout.census(part(ix), part(more), ix, more)


def test_reference_check_counts_crossings_without_overwriting_originals():
    a = np.eye(2)
    b = a[::-1].copy()
    probes = np.stack([a, np.ones_like(b)], axis=1)
    fixed = np.array([[1, 2**-0.5], [1, 2**-0.5]])
    original = fixed.copy()
    result = holdout.reference_sensitivity(a, b, probes, fixed, ["A", "B"])
    assert result["changed_decisions"] == {"A": 2, "B": 0}
    np.testing.assert_array_equal(fixed, original)
    with pytest.raises(AssertionError):
        holdout.reference_sensitivity(a, b, probes, fixed * 0, ["A", "B"])


def test_optional_four_does_not_replace_an_arm_and_repeated_png_is_audited():
    rows = [dict(Dplus=dict(png="best"))]
    assert holdout.released(rows, None)[0] == ["First0", "First", "Dplus"]
    names, combined = holdout.released(rows, [dict(png="control")])
    assert names == ["First0", "First", "Four", "Dplus"]
    assert "Four" not in rows[0] and combined[0]["Dplus"] == rows[0]["Dplus"]
    with pytest.raises(ValueError):
        holdout.released(rows, [])
    data = dict(columns=np.array(names), png_sha256=np.array([["a", "b", "c", "c"]]))
    d = dict(
        cosine=np.array([[0.5, 0.2, 0.19, 0.19]]),
        top1_hit=np.zeros((1, 4), dtype=bool),
        detected=np.ones((1, 4), dtype=bool),
        pred_cls=np.ones((1, 4, 5), dtype=int),
    )
    d["pred_cls"][0, 3, 2] = 2
    check = holdout.identical_outputs(data, d)
    assert list(check) == ["Dplus-Four"]
    assert check["Dplus-Four"]["n"] == check["Dplus-Four"]["classifications"] == 1
    assert check["Dplus-Four"]["max_cosine_delta"] == 0
