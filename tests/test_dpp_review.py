import numpy as np
import pytest

from scripts.portrait_val.dpp import review


def test_distinguish_within_subject_reuse_from_bank_concentration():
    people = np.array([11, 11, 11, 2, 2, 3])
    donors = np.array([5, 5, 6, 5, 5, 6])
    hits = np.array([1, 1, 0, 1, 0, 0], bool)
    metrics = review.exposure(people, donors, hits)
    assert metrics["at_least_half"] == 2 and metrics["highest_tar"] == 2 / 3
    assert metrics["proxies"] == 2 and metrics["largest"] == 4
    assert metrics["effective"] == pytest.approx(1.8)
    assert metrics["same"] == dict(pairs=4, repeat=2, fraction=0.5)
    assert metrics["other"] == dict(pairs=11, repeat=5, fraction=5 / 11)
    assert review.exposure(people[-1:], donors[-1:], hits[-1:])["same"]["fraction"] is None
    with pytest.raises(ValueError):
        review.exposure(people, donors + 60, hits)


def test_attributes_additional_work_even_if_the_first_winner_survives():
    x = dict(repair=[], map_fallback=False, independent=dict(tracked=True))
    rows = [
        dict(mode="scout", adapted=n, attempted=n * 2, expanded=n == 4, proposals=[x] * n,
             seconds=0.2 * n, peak_bytes=2**20, choices=dict(Scout=slot))
        for n, slot in ((2, 0), (4, 1), (4, 3))
    ]
    m = review.budget(rows)
    assert m["extra"] == 2 and m["extra_selected"] == 1
    assert m["attempts"] == 20 / 3 and m["adapted"] == 10 / 3
    assert m["rate"] == 2 / 3 and m["peak_mib"] == 1 and m["p50_ms"] == 800
    rows[-1]["proposals"].pop()
    with pytest.raises(ValueError):
        review.budget(rows)


def test_occluded_eye_excluded_from_core_fill_count():
    eyes = [dict(visible=2, filled=2), dict(visible=20, filled=0)]
    item = dict(eyes=eyes, local=dict(presence=1, eye_gap=0.23), gap=0.06,
                independent=dict(fallback=False, tracked=True))
    assert review.selected([item])["any_filled"] == 0
    eyes[1]["filled"] = 10
    assert review.selected([item])["half_filled"] == 1


def test_correction_is_one_adaptation_but_no_additional_draft():
    x = dict(repair=[], map_fallback=False, independent=dict(tracked=True))
    rows = [
        dict(mode="refined", adapted=n, attempted=16, expanded=False, proposals=[x] * n,
             seconds=1.7, peak_bytes=2**20, choices=dict(Balanced=1, Refined=slot))
        for n, slot in ((16, 1), (17, 1), (17, 16))
    ]
    m = review.budget(rows)
    assert m["corrections"] == 2 and m["accepted"] == 1 and m["extra"] == 0
    assert m["attempts"] == 16 and m["adapted"] == 50 / 3 and m["proposals"] == 50


def test_staged_correction_inherits_its_parent_batch():
    x = dict(repair=[], map_fallback=False, independent=dict(tracked=True))
    rows = [
        dict(mode="scout_eye", adapted=n, attempted=8 if n >= 4 else 4, expanded=n >= 4,
             proposals=[x] * n, seconds=1.3, peak_bytes=2**20,
             choices=dict(ScoutEye=chosen, Scout=parent))
        for n, parent, chosen in ((2, 0, 0), (3, 1, 2), (5, 1, 4), (5, 2, 4), (5, 2, 2))
    ]
    m = review.budget(rows)
    assert (m["extra"], m["extra_selected"]) == (3, 2)
    assert (m["corrections"], m["accepted"]) == (4, 3)
    assert m["attempts"] == 32 / 5 and m["adapted"] == 4 and m["proposals"] == 20
    for key, invalid in (("Scout", 4), ("ScoutEye", 1)):
        row = rows[-1]
        with pytest.raises(ValueError):
            review.budget([dict(row, choices={**row["choices"], key: invalid})])


def test_source_profile_order_invariant_to_eye_scale_and_roll():
    five = np.zeros((10, 5, 2))
    five[:, 1] = [4, 0]
    five[:, 2, 0] = 2 + np.arange(10) * 0.1
    shifted = five @ [[0, 2], [-2, 0]] + [15, 4]
    np.testing.assert_array_equal(review.profile(five), np.arange(10) == 9)
    np.testing.assert_array_equal(review.profile(five), review.profile(shifted))
    with pytest.raises(ValueError):
        review.profile(five * 0)
