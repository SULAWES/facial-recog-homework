from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.eval.external import cgan_identity_transfer as transfer


def test_gallery_averages_unit_train_features_and_retains_labels():
    values = np.array([[4., 0.], [0., 0.5], [0., -2.]])
    gallery, ids = transfer.gallery_centers(values, np.array([8, 8, 2]))
    np.testing.assert_array_equal(ids, [2, 8])
    np.testing.assert_allclose(gallery, [[0, -1], [2**-0.5, 2**-0.5]])
    for bad in (values[:2], values * np.nan, values * 0):
        with pytest.raises(ValueError):
            transfer.gallery_centers(bad, np.array([8, 8, 2]))


def test_transfer_uses_distinct_cutoffs_including_ties_and_paired_union():
    original = np.tile([1, 0], (4, 1))
    anon = np.array([[0, 1], [1, 0], [-1, 0], [-1, 0]])
    scratch = np.array([0.1, 0.5, 0.4, 0.39])
    result = transfer.verification_hits(original, anon, 0.0, scratch, 0.4)
    assert result["cosine"].tolist() == [0, 1, -1, -1]
    assert result["tar"].tolist() == [True, True, False, False]
    assert result["either_verified"].tolist() == [True, True, True, False]
    for wrong in (scratch[:, None], scratch * np.nan, scratch[:1]):
        with pytest.raises(ValueError, match="cross-verifier"):
            transfer.verification_hits(original, anon, 0.0, wrong, 0.4)
    with pytest.raises(ValueError, match="cross-verifier"):
        transfer.verification_hits(original, anon, np.nan, scratch, 0.4)


def test_transfer_weights_and_ordered_prediction_sources_are_locked(tmp_path):
    src = tmp_path / "image"
    src.write_bytes(b"first")
    wrong = tmp_path / "other"
    wrong.write_bytes(b"second")
    with pytest.raises(ValueError, match="weights"):
        transfer.load_model(wrong)
    path = tmp_path / "predictions" / "pins_test.npz"
    path.parent.mkdir()
    lock = transfer.prediction_lock("root", [src, wrong])
    np.savez(path, paths=["a", "b"], lock=lock)
    report = dict(accepted_inventory="root", arrays_sha256={"pins_test": transfer.digest(path)})
    args = tmp_path, report, "pins_test"
    transfer.check_sources(*args, ["a", "b"], [src, wrong])
    with pytest.raises(ValueError, match="changed since FER"):
        transfer.check_sources(*args, ["a", "b"], [wrong, src])
    with pytest.raises(AssertionError):
        transfer.check_sources(*args, ["b", "a"], [src, wrong])
    src.write_bytes(b"edited")
    with pytest.raises(ValueError, match="changed since FER"):
        transfer.check_sources(*args, ["a", "b"], [src, wrong])


def test_transfer_uses_locked_joint_transform_and_rejects_invalid_embeddings(monkeypatch):
    def dataset(*args, **options):
        assert options["identity_normalization"] == "arcface"
        assert options["identity_size"] == 112 and options["canvas_size"] == (256, 256)
        assert options["anonymized"]
        return [(torch.ones((3, 112, 112)), None, 5)]

    monkeypatch.setattr(transfer, "JointImageDataset", dataset)
    model = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="face")])
    args = model, [SimpleNamespace(label=5, split="test")], "image", "geometry"

    def run(_, inputs):
        assert inputs["face"].shape == (1, 3, 112, 112)
        return [np.full((1, 512), 3)]

    model.run = run
    out = transfer.extract(*args, anonymous=True)
    np.testing.assert_allclose(out, np.full((1, 512), 1 / np.sqrt(512)))
    for bad in (np.full((1, 512), np.nan), np.zeros((1, 512)), np.ones((2, 512))):
        model.run = lambda _, inputs, bad=bad: [bad]
        with pytest.raises(ValueError):
            transfer.extract(*args, anonymous=True)


def test_transfer_pins_groups_must_not_reuse_train_paths(monkeypatch):
    def eligible(_, geometry, split, policy, limit):
        count, skipped = {"train": (12280, 47), **transfer.scale.PINS_COUNTS}[split]
        return [
            SimpleNamespace(path=str(i), split=split, label=i % 105) for i in range(count)
        ], skipped

    monkeypatch.setattr(transfer, "_eligible_records", eligible)
    with pytest.raises(ValueError, match="Changed Pins val"):
        transfer.records_by_split(dict(manifest="manifest", geometry_root="geometry"))
