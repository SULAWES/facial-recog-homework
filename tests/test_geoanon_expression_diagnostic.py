from pathlib import Path

import numpy as np
import pytest


def test_stage_measurements_use_face_axes_and_preserve_mouth_sign(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/geoanon"))
    from inspect_expression import BFM, measures

    xy = np.zeros((68, 2))
    for idx, pt in zip(
        BFM,
        [
            (10, 15),
            (30, 15),
            (10, 14),
            (30, 14),
            (10, 16),
            (30, 16),
            (10, 8),
            (30, 8),
            (20, 30),
            (20, 34),
            (12, 29),
            (28, 29),
            (7, 10),
            (13, 8),
            (33, 10),
            (27, 8),
        ],
        strict=True,
    ):
        xy[list(idx)] = pt
    reference = measures(xy, BFM)
    assert reference["lip_gap"] == pytest.approx(0.2)
    assert reference["corner_lift"] == pytest.approx(0.15)
    assert reference["inner_brow_lift_R"] == pytest.approx(0.1)
    rotated = 2 * xy @ np.array([[0.0, 1.0], [-1.0, 0.0]]) + [35, -20]
    assert measures(rotated, BFM) == pytest.approx(reference)
    xy[66, 1] = 29
    assert measures(xy, BFM)["lip_gap"] < 0


def test_appearance_pair_rejects_hidden_changes_and_noop(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/geoanon"))
    from row1_appearance import check_pair

    first = dict(controlnet_prompt_embeds="empty", prompt_embeds="proxy", generator=117)
    second = dict(first, controlnet_prompt_embeds="target")
    check_pair({"null": first, "official_target": second})
    for invalid in (first, dict(second, generator=118), dict(second, prompt_embeds="target_id")):
        with pytest.raises(ValueError):
            check_pair({"null": first, "official_target": invalid})
