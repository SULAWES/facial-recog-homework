from dataclasses import replace

import numpy as np
import pytest
import torch

from scripts.portrait_val.dpp import adapter, supervision


def test_matched_training_differs_only_by_discount_and_can_be_rescored():
    main, fixed = supervision.configs()
    assert main != fixed == replace(main, semantic_floor=main.semantic)
    g = torch.linspace(0, 1, 8)
    weight = torch.linspace(0.68, 2.55, 8)
    raw = {k: torch.ones(8) for k in ("semantic", "au", "privacy", "motion", "stability")}
    raw["semantic"] *= main.semantic
    a, b = (adapter.weighted(raw, torch.ones_like(g), g, weight, cfg) for cfg in (main, fixed))
    for key in ("au", "motion", "privacy", "stability", "geometry"):
        torch.testing.assert_close(a[key], b[key])
    torch.testing.assert_close(b["semantic"], weight * 0.6)
    torch.testing.assert_close(supervision.reference_total(b, g, fixed, main), a["total"])


def test_profile_includes_weak_disagreements_in_separate_count():
    cfg = supervision.configs()[0]
    v = torch.arange(cfg.train + cfg.internal) % 7
    q = v.clone()
    q[v == 2] = 4
    data = dict(
        vit7=torch.eye(7)[v], plus7=torch.eye(7)[q], g=torch.full(v.shape, 0.1),
    )
    data["g"][2] = 1.0
    r = supervision.teacher_profile(cfg, data)
    assert r["internal"]["fear"]["high"] == 1 and r["train"]["fear"]["high"] == 0
    assert r["train"]["fear"]["mismatch"] == r["train"]["fear"]["n"]
    assert r["train"]["fear"]["relative_vit"] == pytest.approx(0.96)
    assert sum(t["n"] for t in r["internal"].values()) == 768


def test_paired_control_direction_is_fixed_minus_adaptive():
    labels = np.tile(np.arange(7), 8)
    a = {k: np.ones(len(labels)) for k in supervision.ACTIVE}
    b = {**a, "vit": (labels != 2).astype(float)}
    table = supervision.pairs(a, b, labels, (labels == 2).astype(float))
    assert table["high"]["n"] == 8 and table["hard"]["n"] == 32
    assert table["hard"]["metrics"]["vit"]["fixed_minus_adaptive"]["mean"] == -0.25
