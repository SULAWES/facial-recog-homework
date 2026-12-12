import numpy as np
import pytest

from scripts.eval.external import cgan_expression_scale as external


def sample():
    return {
        "paths": np.array(["a", "b", "c"]),
        "labels": np.array([0, 0, 1]),
        "boxes": np.array([[5, 3, 40, 47]] * 3),
        "pyfeat_au": np.zeros((3, len(external.AUS))),
        "pyfeat_va": np.zeros((3, 2)),
        **{key + "_fer": np.eye(7)[[1, 2, 2]] for key in external.EVALUATORS},
    }


def test_cross_evaluator_comparison_keeps_same_au_channels_and_va_order():
    original, before, after = sample(), sample(), sample()
    before["scratch_fer"] = np.eye(7)[[1, 2, 4]]
    after["pyfeat_au"][:, external.AUS.index("AU43")] = 1
    after["pyfeat_au"][:, external.AUS.index("AU12")] = 0.5
    before["pyfeat_va"][:, 0] = -0.25
    after["pyfeat_va"][:, 1] = 0.1
    scores = external.compare(original, before, after)
    assert scores["scratch"]["ecr"]["delta"] == pytest.approx(1 / 3)
    assert scores["poster"]["ecr"]["delta"] == 0
    assert scores["au20_mae"]["delta"] == pytest.approx(1.5 / 20)
    assert scores["au12_mae"]["delta"] == pytest.approx(0.5 / 12)
    assert scores["valence_mae"]["delta"] == pytest.approx(-0.25)
    assert scores["arousal_mae"]["delta"] == pytest.approx(0.1)


def test_external_archive_requires_locked_boxes_paths_and_scratch_probabilities():
    expected = sample()
    args = [expected[k] for k in ("paths", "labels", "boxes", "scratch_fer")]
    external.check_archive(sample(), *args)
    for field in ("paths", "labels", "boxes", "scratch_fer"):
        values = sample()
        values[field][0] = "x" if field == "paths" else -1
        with pytest.raises(AssertionError):
            external.check_archive(values, *args)
    values = sample()
    values["pyfeat_au"][0] = np.nan
    with pytest.raises(ValueError, match="pyfeat_au"):
        external.check_archive(values, *args)
    values = sample()
    values["pretrained_fer"] *= -1
    with pytest.raises(ValueError, match="pretrained"):
        external.check_archive(values, *args)


def test_external_replay_checks_history_digest_and_probabilities(tmp_path, monkeypatch):
    monkeypatch.setattr(external.run, "REPORT", tmp_path)
    directory = tmp_path / "predictions"
    directory.mkdir()
    path = directory / "pins_val.npz"
    np.savez(path, lock="old", **sample())
    accepted = {"product_sha256": {"predictions/pins_val.npz": external.digest(path)}}
    current = dict(lock="new", **sample())
    external.replay_val("pins_val", current, accepted)
    current["poster_fer"][0] = current["poster_fer"][1]
    with pytest.raises(AssertionError):
        external.replay_val("pins_val", current, accepted)
    np.savez(path, **current)
    with pytest.raises(ValueError, match="Historical"):
        external.replay_val("pins_val", current, accepted)
