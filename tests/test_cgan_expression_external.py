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


def test_strong_diagnostics_distinguish_threshold_ties_and_closed_set_hits():
    original, anonymous = sample(), sample()
    original["labels"] = np.array([1, 1, 2])
    anonymous["scratch_fer"] = np.eye(7)[[1, 2, 3]]
    cosines = np.array([0.3, 0.4, 0.5])
    hits = np.array([False, False, False])
    result, events = external.strong_diagnostics(original, anonymous, cosines, hits, 0.4)
    assert events.tolist() == [True, False, False]
    assert result["rate"] == pytest.approx(1/3)
    assert result["identity_tar"]["mean"] == 0.75
    assert result["identity_tar"]["above_half"] == 1
    assert result["kappa"]["scratch"] == pytest.approx(0.5)
    assert result["original_agreement"]["scratch_ecr"] == pytest.approx(2/3)
    hits[0] = True
    changed, _ = external.strong_diagnostics(original, anonymous, cosines, hits, 0.4)
    assert changed["count"] == 0
    with pytest.raises(ValueError, match="privacy predictions"):
        external.strong_diagnostics(original, anonymous, cosines[:, None], hits, 0.4)


def test_supported_subset_depends_only_on_originals():
    original, anonymous = sample(), sample()
    for key in ("poster_fer", "emotieff_fer"):
        original[key] = np.eye(7)[[0, 0, 2]]
    original["pretrained_fer"][2] = np.eye(7)[3]  # four agree
    anonymous["scratch_fer"][2] = np.eye(7)[0]
    rest = (np.zeros(3), np.zeros(3, dtype=bool), 0.4)
    result, _ = external.strong_diagnostics(original, anonymous, *rest)
    support = result["original_agreement"]
    assert support["samples"] == 1 and support["scratch_ecr"] == 0
    assert support["counts"] == [0, 0, 1, 0, 0, 0, 0]
    original["poster_fer"][2] = np.eye(7)[3]
    result, _ = external.strong_diagnostics(original, anonymous, *rest)
    assert result["original_agreement"]["scratch_ecr"] is None
