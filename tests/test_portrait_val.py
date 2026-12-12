import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from scripts.portrait_val.adapter import corrected, eye_map, motion_mask, place
from scripts.portrait_val.geoanon_ceiling import bounds
from scripts.portrait_val.protocol import accounting, choose, decide, draw, verify_row


def test_val_draw_independent_replay():
    indices = [2, 75, 1767, 2603]
    draws = {i: draw(i) for i in indices}
    assert draws == {i: draw(i) for i in reversed(indices)}
    for i, ids in draws.items():
        assert ids[0] == np.random.default_rng(42 + i).integers(64)
        assert len(set(ids)) == 4 and set(ids) <= set(range(64))


def test_absolute_expression_and_bounded_positive_feedback():
    mask = motion_mask()
    assert mask.sum() == 45 and not mask[0].any() and mask[9].tolist() == [False, True, True]
    assert not mask[3, 0] and mask[3, 1] and mask[8, 2]
    x = torch.ones(1, 21, 3)
    b = torch.full_like(x, 0.2)
    b[:, 1] = 0
    y = corrected(x, x, torch.zeros_like(x), b)
    assert torch.allclose(y, x + mask * b)
    assert torch.allclose(corrected(x, x, x + 0.1, b), x - mask * 0.05 * (b > 0))


def test_eye_map_forward_and_proxy_only_composite():
    a = np.array([[0.0, 20.0], [20.0, 20.0]])
    b = np.array([[9.0, 10.0], [9.0, 20.0]])
    m = eye_map(a, b)
    np.testing.assert_allclose(cv2.transform(a[None], m)[0], b)
    assert np.linalg.det(m[:, :2]) > 0
    result = place(
        np.full((512, 512, 3), 200, np.uint8),
        np.array([[1.0, 0, 8], [0, 1.0, 5]]),
        np.full((544, 544, 3), 15, np.uint8),
    )
    assert np.all(result[201, 205] == 200) and np.all(result[0, 0] == 15)


def test_no_dropped_failures_and_no_fallback_to_source():
    bad = [dict(slot=i, valid=False) for i in range(8)]
    fail = decide(bad)
    assert all(v["slot"] is None for v in fail.values())
    bad[4].update(valid=True, risk=0.99, passed=False)
    bad[7].update(valid=True, risk=0.98, passed=False)
    fallback = decide(bad)
    assert fallback["eight"] == dict(slot=7, status="privacy_fallback")
    assert fallback["four"]["slot"] is None
    results = accounting([dict(choices=fail), dict(choices=fallback)], "eight")
    assert results == dict(attempts=2, failed=1, incomplete=1, privacy_fallback=1)
    with pytest.raises(ValueError, match="全覆盖"):
        bounds(np.zeros((2, 8)), np.zeros((2, 8, 5)), np.zeros((2, 8)))


def test_tie_break_and_reject_wrong_candidate_order():
    rows = [
        dict(
            slot=i,
            valid=True,
            passed=True,
            errors=[1, 1, 1],
            proxy=draw(75)[i % 4],
            corrected=i >= 4,
            png=f"75/{i}.png",
        )
        for i in range(8)
    ]
    assert choose(rows[::-1])["slot"] == 0
    row = dict(full_index=75, input="x", proxies=draw(75), candidates=rows, choices=decide(rows))
    verify_row(row, 75, "x")
    with pytest.raises(ValueError):
        verify_row(row, 75, "y")
    rows[4]["proxy"] = rows[1]["proxy"]
    with pytest.raises(ValueError):
        verify_row(row, 75, "x")
    with pytest.raises(ValueError):
        decide(rows[::-1])


def test_generator_forbids_evaluator_imports_and_artifacts():
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            """
from scripts.portrait_val.isolation import isolate
isolate()
import scripts.portrait_val.generate
for code in ['import facial_recog.models.face_id', 'import facial_recog.models.fer',
             'import facial_recog.evaluation.external_models',
             'open("checkpoints/face_id/best.pt")','open("checkpoints/fer/best.pt")',
             'open("outputs/reports/val/m3_external_v2/predictions/pins_val.npz")']:
    try: exec(code)
    except PermissionError: continue
    raise AssertionError(code)
""",
        ],
        cwd=Path(__file__).parents[1],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr


def test_export_excludes_self_masks_failures_and_applies_both_budgets(tmp_path):
    from scripts.portrait_val.evaluate import ceilings, pilot
    from scripts.portrait_val.geoanon_ceiling import pilot as reload_pilot

    rows = [
        dict(
            input=f"{i}.jpg",
            proxies=draw(i),
            candidates=[dict(valid=j != 3, passed=j < 2) for j in range(8)],
        )
        for i in range(10)
    ]
    pred = dict(
        top1_hit=np.zeros((10, 9), bool),
        cosine=np.zeros((10, 9)),
        pred_cls=np.ones((10, 9, 5), int),
    )
    pred["top1_hit"][:, 0] = True
    pred["cosine"][:, 1] = 0.5
    pred["pred_cls"][:, [0, 1, 8]] = 0
    packet = pilot(rows, pred)
    assert packet["cosine"].shape == (10, 8)
    assert not packet["valid"][:, 3].any() and not packet["pred_cls"][:, 3].any()
    out = tmp_path / "val.npz"
    np.savez_compressed(out, **packet)
    truth = np.zeros((10, 5), int)
    assert bounds(*reload_pilot(out, packet["paths"], truth))["scratch"] == 0
    assert ceilings(packet, truth)["passed"]["scratch"] is None
    with pytest.raises(ValueError):
        reload_pilot(out, packet["paths"][1:], truth)


def test_screening_can_lower_available_support_without_changing_denominator():
    from scripts.portrait_val.diagnostics import compare

    rows = [
        dict(
            landmarks=[0] * 6,
            candidates=[dict(valid=True, landmarks=[0] * 6, au_mae=0.0) for _ in range(8)],
            choices=dict(first=dict(slot=0), four=dict(slot=1), eight=dict(slot=5)),
        )
    ]
    packet = dict(
        pred_cls=np.ones((1, 8, 5), int),
        valid=np.ones((1, 8), bool),
        passed=np.ones((1, 8), bool),
        cosine=np.zeros((1, 8)),
        top1_hit=np.zeros((1, 8), bool),
    )
    packet["pred_cls"][0, 1] = 0
    packet["passed"][0, 1] = False
    summary = compare(rows, packet, np.zeros((1, 5)))
    assert summary["support_8"] == dict(safe_consistent=1, passed_safe_consistent=0)
    assert summary["eight_vs_four"]["lost_same_proxy"] == 1
