import numpy as np
import pytest
from PIL import Image

from scripts.portrait_val.dpp import file_control as ctl


def test_fixed_budget_has_no_corrective_slot():
    record = dict(
        proposals=list(range(17)), attempted=16, adapted=17,
        choices={"Balanced": 6, "Refined": 16},
    )
    clean = ctl.standard(record)
    assert clean["choices"] == {"Balanced": 6}
    assert clean["adapted"] == len(clean["proposals"]) == 16
    assert record["proposals"][-1] == record["choices"]["Refined"] == 16
    record["choices"]["Balanced"] = 16
    with pytest.raises(ValueError):
        ctl.standard(record)


def test_control_checks_costs_pixels_and_fsynced_result(tmp_path):
    face, mask = tmp_path / "out.png", tmp_path / "matte.png"
    arr = np.zeros((256, 256, 3), "uint8")
    alpha = arr[:, :, 0]
    Image.fromarray(arr).save(face)
    Image.fromarray(alpha).save(mask)
    entry = dict(cost={"total": 1.0}, png=str(face), sha256=ctl.digest(face), matrix=[])
    refs = dict(
        choice=dict(slot=2), proposals=[dict(proxy=i, **entry) for i in range(16)],
        mask=dict(png=str(mask), sha256=ctl.digest(mask)),
    )
    meta = dict(choice=refs["choice"], proposals=[dict(t) for t in refs["proposals"]])
    data = ([arr.copy() for _ in range(16)], arr, alpha, meta)
    assert ctl.verify_old(data, refs, face)["same_candidates"] == 16
    other = tmp_path / "different.png"
    Image.fromarray(arr + 2).save(other)
    with pytest.raises(AssertionError):
        ctl.verify_old(data, refs, other)
    meta["proposals"][13]["cost"] = {"total": 0.5}
    with pytest.raises(ValueError, match="cost"):
        ctl.verify_old(data, refs, face)


def test_only_runnable_policies_and_original_frozen_samples():
    assert ctl.render_mode("Refined") == "refined"
    for arm in ("Legacy", "Balanced", "Expression", "Private"):
        assert ctl.render_mode(arm) == "standard"
    for arm in ("Same", "Scout", "Dplus", "Unknown"):
        with pytest.raises(ValueError):
            ctl.render_mode(arm)
    rows = [dict(full_index=i) for i in reversed(range(2604))]
    assert ctl.sample(rows, False, False) == ctl.direct.RANDOM
    assert ctl.sample(rows, False, True) == ctl.generate.SMOKE[:2]
    assert ctl.sample(rows, True, True) == [ctl.generate.SMOKE[0], 384]
    indices = ctl.sample(rows, True, False)
    assert len(indices) == len(set(indices)) == 128
    np.testing.assert_array_equal(
        [rows[i]["full_index"] for i in indices],
        np.random.default_rng(42).choice(2604, 128, replace=False),
    )
    with pytest.raises(AssertionError):
        ctl.sample(rows[:-1], True, False)
