import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts.portrait_val.adaptive import NEUTRAL, STAGES, evidence, js, scales, score


def sample():
    p = np.zeros((5, 7))
    p[:, NEUTRAL] = [0.2, 0.4, 0.1, 0.2, 0.7]
    p[:, 5] = 1 - p[:, NEUTRAL]
    return p


def test_continuous_costs_use_external_scales_and_preserve_distances():
    ref = np.ones((512, 2)) * [0.5, 0.1]
    ref[-1] = 100
    norm = scales(ref)
    np.testing.assert_allclose(norm, [0.5, 0.1])
    for bad in (ref[:511], ref * 0, ref * np.nan):
        with pytest.raises(ValueError):
            scales(bad)
    q = sample()
    c = score(q, [0.01, 0.02, 0.03, 0], norm, [True] * 4)
    expected = (5 * js(q[0], q[1:]) / 0.5 + 3 * np.array([0.1, 0.2, 0.3, 0])) / 8
    np.testing.assert_allclose(c["costs"]["distance"][:3], expected[:3])
    q[-1] = q[0]
    np.testing.assert_array_equal(
        score(q, [0.01, 0.02, 0.03, 0], norm, [True] * 4)["costs"]["distance"][:3],
        c["costs"]["distance"][:3],
    )


def test_margin_taper_and_one_sided_neutral_drift():
    q = sample()

    def terms():
        return score(q, [0.1] * 4, [1, 1], [True] * 4)

    strong = terms()
    np.testing.assert_allclose(strong["reward"], 0.6 * q[1:, 5])
    np.testing.assert_allclose(strong["neutral_penalty"], [0.12, 0, 0, 0.3])
    q[0, [NEUTRAL, 5]] = [0.45, 0.55]
    np.testing.assert_allclose(terms()["reward"], 0.1 * q[1:, 5])
    q[0, [NEUTRAL, 5]] = [0.5, 0.5]
    assert terms()["confidence_margin"] == 0
    assert len(set(terms()["slots"].values())) == 1
    q[0, [NEUTRAL, 5]] = [0.65, 0.35]
    assert terms()["neutral_penalty"] == [0] * 4
    np.testing.assert_allclose(terms()["reward"], 0.3 * q[1:, NEUTRAL])


def test_ties_choose_first_admissible_and_invalid_rows_abort():
    q = sample()
    q[1:] = q[0]
    assert score(q, [0] * 4, [1, 1], [False, True, True, True])["slots"] == dict.fromkeys(STAGES, 1)
    with pytest.raises(ValueError, match="admissible"):
        score(q, [0] * 4, [1, 1], [False] * 4)
    for bad in (q[:-1], q * 0.8, q * np.nan):
        with pytest.raises(ValueError):
            score(bad, [0] * 4, [1, 1], [True] * 4)


def test_teacher_replay_rejects_candidate_or_class_probability_mismatch():
    q = sample()
    cs = [
        dict(
            valid=True,
            corrected=False,
            slot=i,
            sha256=str(i),
            passed=True,
            errors=[js(q[0], p), 0.1, 0],
        )
        for i, p in enumerate(q[1:])
    ]
    row = dict(input="a", full_index=4, candidates=cs)
    assert evidence(row, q, [1, 1])["source_class"] == "sad"
    with pytest.raises(AssertionError):
        evidence(row, q[[0, 2, 1, 3, 4]], [1, 1])
    with pytest.raises(ValueError):
        evidence(dict(row, candidates=cs[::-1]), q, [1, 1])


def test_selection_blocks_old_and_new_formal_artifacts():
    code = """
from scripts.portrait_val.adaptive_guard import isolate_selection
isolate_selection()
import scripts.portrait_val.select_adaptive384
for stmt in ['import facial_recog.models.face_id', 'import facial_recog.models.fer',
             'import facial_recog.evaluation.external_models',
             'import scripts.portrait_val.score384',
             'open("outputs/reports/val/portrait_val384/evaluation/predictions.npz")',
             'open("outputs/reports/val/portrait_val384_adaptive/evaluation/results.json")',
             'open("outputs/reports/val/controlnet_organs512_subset384/joint.npz")',
             'open("checkpoints/fer/weights.pt")']:
    try: exec(stmt)
    except PermissionError: continue
    raise AssertionError(stmt)
"""
    subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parents[1], check=True)


def test_post_freeze_metrics_keep_separate_denominators_and_paired_weights():
    from scripts.portrait_val.score_adaptive384 import summarize

    a = np.arange(7)
    truth = np.repeat(a[:, None], 5, axis=1)
    classes = np.repeat(truth[:, None], 4, axis=1)
    classes[5, 1] = NEUTRAL
    orig = dict(probabilities=np.eye(7)[truth], labels=a, au=np.zeros((7, 20)))
    pred = dict(
        pred_cls=classes,
        cosine=np.zeros((7, 4)),
        top1_hit=np.zeros((7, 4), bool),
        au=np.zeros((7, 4, 20)),
    )
    slots = {k: np.zeros(7, int) for k in ("first", "four", *STAGES)}
    slots["adaptive"][5] = 1
    w = np.array([1, 1, 1, 1, 1, 3, 1])
    arms, paired = summarize(slots, pred, orig, w)
    arm = arms["adaptive"]
    assert arm["metrics"]["scratch"]["mean"] == pytest.approx(6 / 9)
    assert arm["metrics"]["nonneutral"]["mean"] == pytest.approx(5 / 8)
    assert arm["metrics"]["sad_to_neutral"]["mean"] == 1
    assert arm["counts"]["nonneutral"] == dict(n=6, hits=5)
    assert paired["adaptive_minus_four"]["changed"] == 1
    assert paired["adaptive_minus_four"]["metrics"]["scratch"]["mean"] == pytest.approx(-3 / 9)
