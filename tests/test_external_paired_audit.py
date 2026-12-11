import runpy
from pathlib import Path

import numpy as np


def test_cluster_macro_reweights_each_class_and_exposes_missing_support():
    path = Path(__file__).resolve().parents[1] / "scripts/eval/external/paired_audit.py"
    macro_draws = runpy.run_path(str(path))["macro_draws"]
    orig = np.eye(7)[[0, 0, 1]]
    anon = np.eye(7)[[0, 1, 1]]
    result = macro_draws(orig, anon, np.array([0, 0, 1]), np.array([[1, 1], [2, 0], [0, 2]]))
    np.testing.assert_allclose(result, [0.75, np.nan, np.nan])


def test_organs512_refuses_reordered_seed_pair(monkeypatch):
    from copy import deepcopy

    import pytest

    folder = Path(__file__).resolve().parents[1] / "scripts/eval/external"
    monkeypatch.syspath_prepend(str(folder))
    check_pair = runpy.run_path(str(folder / "controlnet_organs512.py"))["check_pair"]
    common = dict.fromkeys(
        (
            "split seed seed_policy generation_batch_size scheduler num_inference_steps "
            "effective_num_inference_steps eta guidance_scale strength control_guidance_start "
            "control_guidance_end controlnet_conditioning_scale prompt negative_prompt "
            "pretrained_model_path precision canvas_size input_manifest"
        ).split(),
        1,
    )
    paths = ["a.jpg", "b.jpg"]
    old = dict(
        common,
        diffusion_size=[256, 256],
        composition=dict(mask_feather_radius=5, align_color=False),
        items=[
            dict(
                input=p,
                output=Path(p).with_suffix(".png").as_posix(),
                status="ok",
                mask_source="cached_inner_face_mask",
            )
            for p in paths
        ],
    )
    new = dict(deepcopy(old), condition_mode="organs", diffusion_size=[512, 512])
    check_pair(old, new, paths)
    new["items"].reverse()
    with pytest.raises(ValueError, match="Sample order"):
        check_pair(old, new, paths)
    new["items"].reverse()
    new["seed"] += 1
    with pytest.raises(ValueError, match="setting: seed"):
        check_pair(old, new, paths)


def test_subset384_uses_population_weights_inside_each_original_class(monkeypatch):
    folder = Path(__file__).resolve().parents[1] / "scripts/eval/external"
    monkeypatch.syspath_prepend(str(folder))
    metrics = runpy.run_path(str(folder / "controlnet_subset384.py"))["metrics"]
    y = np.array([0, 0, 1, 2, 3, 4, 5, 6])
    pred = np.eye(7)[[0, 1, 1, 2, 3, 4, 5, 6]]
    weights = np.array([3, 1, 1, 1, 1, 1, 1, 1])
    cosines = np.array([0.5, 0, 0, 0, 0, 0, 0, 0])
    row = metrics({"m": y}, {"m_fer": pred}, cosines, 0.5, weights)
    np.testing.assert_allclose([row["tar"], row["m"]], [0.3, (6 + .75)/7])


def test_selected_indices_use_full_geometry_valid_order(tmp_path):
    import json

    import pytest

    from facial_recog.datasets.manifest import ImageRecord, selected_indices

    records = [ImageRecord(f"{i}.jpg", "val", i, str(i)) for i in range(10)]
    path = tmp_path / "selection.json"
    items = [dict(input=records[i].path, full_index=i) for i in (3, 7)]
    path.write_text(json.dumps({"items": items}))
    assert selected_indices(path, records) == [3, 7]
    items[1]["full_index"] = 5
    path.write_text(json.dumps({"items": items}))
    with pytest.raises(ValueError, match="paths"):
        selected_indices(path, records)
