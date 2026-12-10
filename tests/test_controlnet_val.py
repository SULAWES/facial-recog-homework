from pathlib import Path

import numpy as np
import pytest

from facial_recog.cli.eval_au import validate_reference
from facial_recog.core.config import load_runtime_config
from facial_recog.models.anonymizer.controlnet import strength_run_name

ROOT = Path(__file__).resolve().parents[1]


def test_controlnet_val_matches_cgan_and_dense_contains_baseline():
    cgan = load_runtime_config(ROOT / "configs/eval/joint_val_v6_best.yaml", "joint_eval")
    configurations = {}
    for phase, strengths in (("baseline", [0, .25, .5, .75, 1]),
                             ("dense", [i / 20 for i in range(21)]),
                             ("dense_band", [i / 20 for i in range(12, 20)])):
        config = load_runtime_config(
            ROOT / f"configs/eval/joint_controlnet_val_{phase}.yaml", "joint_eval")
        quality = load_runtime_config(
            ROOT / f"configs/eval/quality_controlnet_val_{phase}.yaml", "quality_eval")
        for section in ("data", "models", "privacy", "utility"):
            assert config[section] == cgan[section]
        names = [strength_run_name(s) for s in strengths]
        assert config["anonymized"]["runs"] == names
        assert [r["strength"] for r in quality["runs"]] == strengths
        assert [r["root"] for r in quality["runs"]] == [
            config["anonymized"]["root"] + "/" + n for n in names]
        assert config["output"]["report"].startswith("outputs/reports/val/controlnet_v1/")
        assert quality["data"]["split"] == "val"
        configurations[phase] = config
    assert set(configurations["baseline"]["anonymized"]["runs"]) < set(
        configurations["dense"]["anonymized"]["runs"])
    assert set(configurations["baseline"]["anonymized"]["runs"]).intersection(
        configurations["dense_band"]["anonymized"]["runs"]) == {"controlnet_strength0p75"}


def test_au_reference_rejects_reordered_samples_and_changed_teacher_outputs():
    target = np.zeros((2, 12), dtype=np.float32)
    assert validate_reference(["a", "b"], target, ["a", "b"], target.copy()) == 0
    with pytest.raises(ValueError, match="paths/order"):
        validate_reference(["a", "b"], target, ["b", "a"], target)
    with pytest.raises(ValueError, match="targets differ"):
        validate_reference(["a", "b"], target, ["a", "b"], target + .01)
    with pytest.raises(ValueError, match="shape/values"):
        validate_reference(["a", "b"], target, ["a", "b"], np.full((2, 12), np.nan))
