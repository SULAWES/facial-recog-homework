import numpy as np
import pytest

from scripts.portrait_val.motion_metrics import Paired, decision_slots, estimate, transitions


def test_invalid_or_rejected_stays_in_denominator():
    items = [
        dict(C=dict(valid=v, passed=p, accepted=a))
        for v, p, a in [
            (True, True, True),
            (True, True, False),
            (True, False, False),
            (False, False, False),
        ]
    ]
    raw, final = decision_slots(items, "C", 2)
    assert raw.tolist() == [2, 2, 0, 0]
    assert final.tolist() == [2, 0, 0, 0]
    items[-1]["C"]["accepted"] = True
    with pytest.raises(ValueError):
        decision_slots(items, "C", 2)


def test_bootstrap_uses_same_clusters_and_conditional_denominator():
    boot = Paired([0, 0, 1, 1], [1, 1, 2, 2])
    x = np.array([0, 0, 1, 1])
    assert estimate(boot.ratio(x))["mean"] == pytest.approx(2 / 3)
    delta = boot.ratio(x) - boot.ratio(1 - x)
    assert estimate(delta)["mean"] == pytest.approx(1 / 3)
    assert set(delta).issubset({-1.0, 1.0, delta[0]})
    val = estimate(boot.ratio(x, x == 1))
    assert 0 < val["valid_draws"] < 5000 and val["ci95"] == [1, 1]
    assert transitions(x, x * 0, x * 0 + 1, np.ones(4, bool)) == dict(
        n=4, before=2, after=2, rescued=2, lost=2
    )


def test_post_hoc_groups_do_not_change_endpoints():
    from scripts.portrait_val.score_motion384 import INDEX, diagnose

    targets = INDEX % 7
    pred = np.tile(targets[:, None], (1, 3))
    pred[:104, 0] = (targets[:104] + 1) % 7
    pred[110, 2] = (targets[110] + 1) % 7
    missing = INDEX < 104
    obs = [{k: dict(reason="accepted" if i % 2 else "au_not_lower") for k in "BC"} for i in INDEX]
    slots = {k: ((INDEX % 2) * j) for j, k in enumerate("BC", 1)}
    slots.update({k + "_screen": np.full_like(INDEX, j) for j, k in enumerate("BC", 1)})
    result = diagnose(obs, slots, targets, pred, missing, np.ones(len(INDEX)))
    assert result["C"]["groups"]["missing104"]["final"]["rescued"] == 52
    assert result["C"]["groups"]["all"]["rejected"]["lost"] == 1
    assert result["B"]["groups"]["all"]["before_gate"]["rescued"] == 104
    assert result["B"]["groups"]["all"]["final"]["n"] == 384


def test_motion_slots_use_source_geometry_and_reject_hash_mismatch():
    from scripts.portrait_val.score_motion384 import INDEX, image_rows

    row = dict(
        input="a.jpg",
        box=[1, 2, 3, 4],
        five=[[1, 2]] * 5,
        candidates=[dict(png="0/0.png", sha256="a")],
    )
    b = dict(valid=True, passed=True, accepted=False, png="0/B.png", sha256="b", final_sha256="a")
    c = dict(valid=False, accepted=False, final_sha256="a")
    records = [dict(slot=0, B=b, C=c) for _ in INDEX]
    slots, raw, views = image_rows([row] * 384, records)
    assert np.all(slots["B_screen"] == 1) and not slots["B"].any() and not slots["C"].any()
    assert raw[0]["box"] == row["box"] and views[0]["five"] == row["five"]
    records[1]["B"] = dict(b, final_sha256="b")
    with pytest.raises(ValueError, match="fallback"):
        image_rows([row] * 384, records)
