import copy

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
