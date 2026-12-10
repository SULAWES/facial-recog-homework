import json
from pathlib import Path

import pytest

from facial_recog.cli import eval_joint, eval_quality
from facial_recog.core.config import load_runtime_config, load_yaml
from facial_recog.datasets.manifest import ImageRecord

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("saved_split", [None, "test", "val"])
@pytest.mark.parametrize("module", [eval_joint, eval_quality])
def test_val_run_requires_explicit_matching_manifest_split(tmp_path, module, saved_split):
    from PIL import Image

    folder = tmp_path / "run"
    folder.mkdir()
    Image.new("RGB", (32, 32)).save(folder / "face.png")
    manifest = dict(coordinate_space="geometry_canvas", canvas_size=[32, 32], items=[
        dict(input="face.jpg", status="ok", mask_source="cached_inner_face_mask")])
    if saved_split is not None:
        manifest["split"] = saved_split
    (folder / "manifest.json").write_text(json.dumps(manifest))
    records = [ImageRecord("face.jpg", "val", 0, "person")]
    kwargs = dict(canvas_size=(32, 32))
    if module is eval_joint:
        kwargs["require_exact_subset"] = True
    if saved_split == "val":
        assert module._validate_run(folder, records, **kwargs)["split"] == "val"
    else:
        with pytest.raises(ValueError, match="split"):
            module._validate_run(folder, records, **kwargs)


def test_cgan_val_configs_share_subset_evaluators_and_independent_outputs():
    labels = ("v6_best", "v6_last", "structure_rgb_best", "structure_rgb_last")
    configs = [load_runtime_config(ROOT / f"configs/eval/joint_val_{label}.yaml", "joint_eval")
               for label in labels]
    for config in configs:
        assert config["data"] == configs[0]["data"] and config["data"]["split"] == "val"
        assert config["models"] == configs[0]["models"]
        assert config["anonymized"]["root"].startswith("outputs/val/")
        assert config["output"]["report"].startswith("outputs/reports/val/")
    quality = load_runtime_config(ROOT / "configs/eval/quality_cgan_val.yaml", "quality_eval")
    expected = {c["anonymized"]["root"] + "/" + r for c in configs
                for r in c["anonymized"]["runs"]}
    assert len(expected) == 12
    assert {r["root"] for r in quality["runs"]} == expected
    assert quality["data"]["split"] == "val"
    assert quality["data"]["reference_cache"].startswith("outputs/val/")


@pytest.mark.parametrize("kind,filename", [
    ("joint_eval", "joint_val_v6_best.yaml"), ("quality_eval", "quality_cgan_val.yaml"),
])
def test_evaluation_yaml_rejects_unknown_split(tmp_path, kind, filename):
    import yaml

    config = load_yaml(ROOT / "configs/eval" / filename)
    config["data"]["split"] = "typo"
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="split"):
        load_runtime_config(path, kind)



def test_quality_reference_rejects_cross_split_cache_images(tmp_path):
    from PIL import Image

    cache = tmp_path / "reference"
    cache.mkdir()
    Image.new("RGB", (256, 256)).save(cache / "foreign_test_image.png")
    records = [ImageRecord("val_image.jpg", "val", 0, "person")]
    with pytest.raises(ValueError, match="outside the evaluation subset"):
        eval_quality._materialize_reference(records, tmp_path, tmp_path, cache, (256, 256))
