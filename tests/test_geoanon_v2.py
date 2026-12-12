import copy
from pathlib import Path

import numpy as np
import pytest

from facial_recog.models.anonymizer.compatibility import (
    MAX_ID_COSINE,
    SHORTLIST,
    choose,
    neutral_shape,
    rank_candidates,
    validate_plan,
)


def candidates():
    appearance = dict(style=0, age_band=0, jaw_shadow=0.0, cheek_light=0.5)
    source = dict(shape=np.zeros((68, 3)), appearance=appearance, identity=np.array([1.0, 0.0]))
    proxies = []
    for index, cosine in enumerate([0.8, 0.18, 0.1, 0.05, -0.05, -0.1, 0.0, 0.01]):
        proxies.append(
            dict(
                proxy=f"p{index}",
                seed=index,
                identity=np.array([cosine, np.sqrt(1 - cosine**2)]),
                shape=source["shape"] + index * 0.001,
                appearance=appearance
                if index < 7
                else dict(appearance, style=1, age_band=2, jaw_shadow=1.0),
            )
        )
    return source, proxies


def test_gate_excludes_near_identity_then_samples_compatible_subset():
    source, bank = candidates()
    ranked = rank_candidates(source, bank)
    assert ranked[0]["proxy"] == "p0" and not ranked[0]["eligible"]
    assert ranked[-1]["proxy"] == "p7"
    assert {choose(ranked, i)["proxy"] for i in range(100)} == {f"p{i}" for i in range(1, 6)}
    assert choose(ranked, 42) == choose(ranked, 42)
    with pytest.raises(ValueError):
        choose(ranked[:2], 42)
    bank[1]["identity"] = np.array([np.nan, 0.0])
    with pytest.raises(ValueError):
        rank_candidates(source, bank)


def test_static_shape_translation_scale_and_validation():
    shape = np.arange(204).reshape(68, 3)
    np.testing.assert_allclose(neutral_shape(shape), neutral_shape(shape * 4 + 55))
    with pytest.raises(ValueError):
        neutral_shape(np.zeros_like(shape))


def test_validate_frozen_plan_replays_seed_and_order():
    source, bank = candidates()
    ranked = rank_candidates(source, bank)
    header = dict(
        bank_sha256="bank", config_sha256="cfg", input_manifest_sha256="pins", assets={}, seed=42
    )
    item = dict(input="a.jpg", full_index=7, candidates=ranked, selected=choose(ranked, 49))
    plan = dict(**header, items=[item], max_id_cosine=MAX_ID_COSINE, shortlist_size=SHORTLIST)
    params = ([(7, "a.jpg")], [(p, None) for p in bank], header)
    assert validate_plan(plan, *params)[7] == item
    for key, value in [
        ("input", "wrong.jpg"),
        ("full_index", 6),
        ("selected", choose(ranked, 50)),
        ("candidates", ranked[::-1]),
    ]:
        with pytest.raises(ValueError):
            validate_plan(dict(plan, items=[{**item, key: value}]), *params)
    corrupted = copy.deepcopy(plan)
    corrupted["items"][0]["candidates"][0]["eligible"] = True
    with pytest.raises(ValueError):
        validate_plan(corrupted, *params)


def test_paired_report_preserves_identity_clusters_and_common_support(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/geoanon"))
    from report_v2 import RUNS, mouth_diagnostics, paired_interval

    # Opposite changes cancel only when both photos of one subject stay together.
    result = paired_interval(np.array([1.0, -1.0, 0.0]), np.array(["a", "a", "b"]))
    assert result["ci95"] == [0.0, 0.0]
    assert result["lower"] == result["higher"] == 1
    cases = []
    for value in range(5):
        runs = {r: dict(observed=dict(lip_gap=4 - value, corner_lift=value)) for r in RUNS}
        cases.append(dict(source=dict(lip_gap=value, corner_lift=-value), runs=runs))
    del cases[-1]["runs"][RUNS[2]]["observed"]
    stats = mouth_diagnostics(cases, [True] * 4 + [False])
    assert stats["lip_gap_top"]["source"] == 3
    assert stats["lip_gap_top"][RUNS[0]] == 1
    assert stats["corner_lift_bottom"][RUNS[2]] == 3
    assert mouth_diagnostics(cases, [False] * 5) == {}


def test_cost_reduction_is_separate_from_expression_outcome(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/geoanon"))
    from report_v2 import selection_stats

    source, bank = candidates()
    ranked = rank_candidates(source, bank)
    result = choose(ranked, 42)
    row = dict(
        input="a",
        candidates=ranked,
        random_proxy="p7",
        selected=result,
        appearance=source["appearance"],
    )
    case = dict(
        input="a",
        runs=dict(
            B_random=dict(proxy="p7", au_mae=0.1, mean_ecr=0.6),
            C_compatible=dict(proxy=result["proxy"], au_mae=0.2, mean_ecr=0.6),
        ),
    )
    proxies = {r["proxy"]: r for r in bank}
    stats = selection_stats([row], proxies, [case])
    assert stats["gate_changed_draw"] == 1
    assert stats["lower_cost_than_random"]["au_mae"]["higher"] == 1
    assert stats["lower_cost_than_random"]["mean_ecr"]["higher"] == 0
    with pytest.raises(ValueError):
        selection_stats([row], proxies, [dict(case, input="b")])
