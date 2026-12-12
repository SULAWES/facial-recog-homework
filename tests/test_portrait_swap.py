import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts.portrait_val.protocol import draw
from scripts.portrait_val.simswap224 import alignment, alpha_mask, compose, crop
from scripts.portrait_val.swap_rules import design, ledger_counts, select, verify_choices


def candidates():
    return [
        dict(
            slot=j % 4,
            proxy=i,
            valid=True,
            passed=True,
            risk=j / 10,
            errors=[1, 1, 1],
            png=str(j),
            sha256=str(j),
        )
        for j, i in enumerate(draw(7) * 2)
    ]


def test_mix_only_uses_prespecified_slots():
    cs = candidates()
    cs[4]["errors"] = [0, 0, 0]
    cs[6]["errors"] = [0.5, 0.5, 1]
    picks = select(7, cs)
    assert [v["column"] for v in picks.values()] == [0, 4, 0, 4, 6]
    verify_choices(7, cs, picks)
    picks["Mix4"]["column"] = 4
    with pytest.raises(ValueError):
        verify_choices(7, cs, picks)
    cs[5]["proxy"] = cs[4]["proxy"]
    with pytest.raises(ValueError):
        select(7, cs)


def test_single_screen_and_empty_pool_are_audited():
    cs = candidates()
    for r in cs[4:]:
        r["passed"] = False
    cs[6]["risk"] = 0.01
    picks = select(7, cs)
    assert picks["S0"]["column"] == 4 and picks["S0"]["status"] == "screen_failed"
    assert picks["S4"]["column"] == 6 and picks["S4"]["status"] == "privacy_fallback"
    for r in cs[4:]:
        r.update(valid=False, failure="no_face")
    picks = select(7, cs)
    assert picks["S0"]["column"] == 4 and picks["S4"]["column"] is None
    del cs[4]["png"]
    counts = ledger_counts([dict(candidates=cs, choices=select(7, cs))])
    assert counts["S0"]["delivered"] == 0 and counts["S0"]["attempted"] == 1
    assert counts["S4"]["missing"] == 1 and counts["S4"]["invalid"] == 4


def test_alignment_direction_mask_and_color():
    pts = np.array([[50, 60], [110, 60], [80, 90], [60, 100], [100, 100]], np.float32)
    matrix = np.array([[1.0, 0, -20], [0, 1, -10]])
    tr = alignment(pts, lambda *a, **kw: (matrix, 2))
    target = np.zeros((256, 256, 3), np.uint8)
    target[80, 90, 0] = 255
    patch = crop(target, tr)
    assert patch[70, 70, 0] == 255
    inner = np.zeros((256, 256), np.uint8)
    inner[50:170, 60:190] = 255
    alpha = alpha_mask(inner, tr)
    patch[70, 70] = [0, 0, 255]
    out = compose(target, patch, tr, alpha)
    assert out[80, 90].tolist() == [0, 0, 255]
    assert not alpha[inner == 0].any() and 0 < alpha[50, 80] < 255
    with pytest.raises(ValueError):
        compose(target, crop(target, tr), tr, alpha)
    with pytest.raises(ValueError):
        alignment(pts[[1, 0, 2, 3, 4]], None)


def test_precommit_blind_and_pairs():
    a = design()
    assert a == design() and sorted(a["blind"]["order"]) == list(range(384))
    assert a["comparisons"] == [["Mix4", "A"], ["S4", "A"], ["S0", "L0"]]


def test_isolation():
    code = """
from scripts.portrait_val.swap_guard import isolate_swap
isolate_swap()
from scripts.portrait_val import swap384
for stmt in ['import facial_recog.models.face_id','import facial_recog.models.fer',
             'import facial_recog.evaluation','import scripts.portrait_val.score_swap384',
             'import scripts.portrait_val.swap_blind','open("checkpoints/face_id/m.pt")',
             'open("outputs/reports/val/portrait_val384_motion/selection.json")',
             'open("outputs/reports/val/portrait_val384/evaluation/predictions.npz")',
             'open("outputs/reports/val/portrait_val384_swap224/evaluation/results.json")',
             'open("outputs/reports/val/controlnet_organs512_subset384/selection.json")',
             'open("outputs/reports/val/portrait_val384/selection.json","r+")']:
    try: exec(stmt)
    except PermissionError: continue
    raise AssertionError(stmt)
"""
    subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parents[1], check=True)


def test_design_weights_and_strata():
    from scripts.portrait_val.score384 import design as weights

    sizes = [118, 474, 651, 1361]
    quotas = [57, 83, 96, 148]
    rows = [dict(stratum=i, weight=sizes[i] / q) for i, q in enumerate(quotas) for _ in range(q)]
    plan = dict(items=rows, stratum_sizes=sizes, quotas=quotas)
    assert weights(plan)[1].sum() == pytest.approx(2604)
    rows[0]["weight"] += 0.01
    with pytest.raises(AssertionError):
        weights(plan)


def test_paired_misses_and_attribution():
    from scripts.portrait_val.score_swap384 import diagnose

    # Hard rows: absent, excluded, blocked, lost ranking, retained.
    matched = np.zeros((8, 8), bool)
    matched[[1, 2, 3, 4, 5, 6, 7], [4, 7, 7, 6, 2, 3, 0]] = True
    passed = np.ones_like(matched)
    passed[2, 7] = passed[5, 2] = False
    slots = dict(
        L0=np.zeros(8, int),
        S0=np.full(8, 4),
        A=np.zeros(8, int),
        S4=np.full(8, 4),
        Mix4=np.array([0, 0, 0, 0, 6, 1, 1, 1]),
    )
    result, hard = diagnose(matched, passed, slots, np.arange(1, 9))
    assert hard.sum() == 5 and all(r["n"] == 1 for r in result["hard_mix"].values())
    assert result["L_blocked"]["n"] == result["L_ranked_out"]["n"] == 1
    assert result["Mix4"]["lost_on_A"]["weight"] == 8
    assert result["Mix4"]["final"]["contribution"] == pytest.approx(5 / 36)
    slots["Mix4"][0] = 4
    with pytest.raises(ValueError):
        diagnose(matched, passed, slots, np.arange(1, 9))


def test_blind_key_is_separate_and_diagnostics_do_not_overlap():
    from scripts.portrait_val.swap_blind import page, sample, summarize

    hard = np.arange(384) < 104
    cases = sample(design()["blind"], hard)
    assert len({i for i, _, _ in cases}) == 40
    assert all(hard[i] and g == "diagnostic" for i, g, _ in cases[32:])
    html, token = page([["test"] * 3] * 2)
    assert "S4" not in html and "blind_key" not in html and "__PANELS__" not in html
    key = dict(
        survey=token,
        rows=[dict(group="random", sides=["A", "S4"]), dict(group="diagnostic", sides=["S4", "A"])],
    )
    result = summarize(key, dict(survey=token, answers=[[0] * 6, [0] * 6]))
    assert result["random"]["整体表情"] == {"A": 1}
    assert result["diagnostic"]["眉眼"] == {"S4": 1}
    with pytest.raises(ValueError):
        summarize(key, dict(survey=token, answers=[[None] * 6, [1] * 6]))
