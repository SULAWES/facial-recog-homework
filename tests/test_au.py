import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from facial_recog.datasets.anonymizer import AnonymizationDataset
from facial_recog.datasets.manifest import ImageRecord, write_manifest
from facial_recog.models.anonymizer import au as au_module
from facial_recog.models.anonymizer.au import LibreFaceAUTeacher, au_preprocess
from facial_recog.preprocessing.au import (
    LEFT_EYE,
    LIPS,
    RIGHT_EYE,
    flip_alignment_quad,
    libreface_alignment_quad,
)
from facial_recog.preprocessing.face_geometry import geometry_from_landmarks, save_geometry
from facial_recog.trainers.cgan import ConditionalGANTrainer


class TinyRegressor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bn = nn.BatchNorm1d(3)
        self.dropout = nn.Dropout(0.5)
        self.head = nn.Linear(3, 12)

    def forward(self, images):
        return self.head(self.dropout(self.bn(images.mean(dim=(2, 3)))))


class TinyIdentity(nn.Module):
    def forward(self, images, theta):
        return F.normalize(images.mean(dim=(2, 3)), dim=1)


def _teacher(tmp_path, monkeypatch):
    monkeypatch.setattr(au_module, "_LibreFaceRepVGG", TinyRegressor)
    path = tmp_path / "teacher.pt"
    torch.save({"model": TinyRegressor().state_dict()}, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return LibreFaceAUTeacher(path, digest)


def _quad(batch=1):
    return torch.tensor([[[0., 0.], [0., 63.], [63., 63.], [63., 0.]]]).repeat(batch, 1, 1)


def _trainer(tmp_path, teacher=None, weight=0.0):
    generator = nn.Conv2d(3, 3, 1)
    discriminator = nn.Conv2d(3, 1, 1)
    g_opt = torch.optim.Adam(generator.parameters())
    d_opt = torch.optim.Adam(discriminator.parameters())
    return ConditionalGANTrainer(
        generator, discriminator, TinyIdentity(), F.normalize(torch.randn(4, 3), dim=1),
        proxy_maximum_similarity=0.1, push_margin=0.3,
        generator_optimizer=g_opt, discriminator_optimizer=d_opt,
        generator_scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(g_opt, 2),
        discriminator_scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(d_opt, 2),
        device=torch.device("cpu"), checkpoint_dir=tmp_path, amp_dtype=torch.bfloat16,
        alpha_zero_probability=0.2, alpha_one_probability=0.3,
        adversarial_weight=1., identity_weight=8., expression_weight=12.,
        reconstruction_weight=20., push_weight=4., align_color=True,
        gradient_clip_norm=5., ada_initial_probability=0., ada_maximum_probability=1.,
        ada_target=0.6, ada_interval=4, ada_speed_kimg=500.,
        ada_brightness=0.1, ada_contrast=0.2, au_teacher=teacher, au_weight=weight,
    )


def test_teacher_freezes_buffers_preserves_rng_and_keeps_raw_outputs(tmp_path, monkeypatch):
    teacher = _teacher(tmp_path, monkeypatch)
    path = tmp_path / "teacher.pt"
    before_rng = torch.random.get_rng_state().clone()
    teacher = LibreFaceAUTeacher(path, hashlib.sha256(path.read_bytes()).hexdigest())
    assert torch.equal(torch.random.get_rng_state(), before_rng)
    teacher.train(True)
    assert not any(module.training for module in teacher.modules())
    assert not any(p.requires_grad for p in teacher.parameters())
    with torch.no_grad():
        teacher.model.head.weight.zero_()
        teacher.model.head.bias.fill_(-2.)
    buffers = {k: v.clone() for k, v in teacher.named_buffers()}
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output = teacher(torch.rand(1, 3, 64, 64), _quad())
    assert output.dtype == torch.float32
    torch.testing.assert_close(output, torch.full((1, 12), -2.))
    assert all(torch.equal(v, buffers[k]) for k, v in teacher.named_buffers())


def test_teacher_rejects_hash_and_incompatible_weights(tmp_path, monkeypatch):
    _teacher(tmp_path, monkeypatch)
    path = tmp_path / "teacher.pt"
    with pytest.raises(ValueError, match="SHA-256"):
        LibreFaceAUTeacher(path, "0" * 64)
    state = TinyRegressor().state_dict()
    del state["head.weight"]
    torch.save({"model": state}, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        LibreFaceAUTeacher(path, hashlib.sha256(path.read_bytes()).hexdigest())


def test_preprocessing_flip_matches_mirrored_aligned_pixels():
    torch.manual_seed(17)
    image = torch.rand(1, 3, 64, 64)
    quad = np.array([[3., 4.], [5., 58.], [59., 60.], [57., 6.]], dtype=np.float32)
    original = au_preprocess(image, torch.from_numpy(quad)[None])
    mirrored = au_preprocess(
        image.flip(-1), torch.from_numpy(flip_alignment_quad(quad, 64))[None]
    )
    torch.testing.assert_close(mirrored, original.flip(-1), rtol=1e-4, atol=3e-5)


def test_quad_uses_eye_mouth_geometry_and_rejects_invalid_landmarks():
    points = np.zeros((478, 2), dtype=np.float32)
    points[list(LEFT_EYE)] = (160., 100.)
    points[list(RIGHT_EYE)] = (96., 100.)
    points[list(LIPS)] = (128., 164.)
    expected = np.array([[0., -21.6], [0., 234.4], [256., 234.4], [256., -21.6]])
    np.testing.assert_allclose(libreface_alignment_quad(points), expected, atol=1e-5)
    points[:] = 0
    with pytest.raises(ValueError, match="Degenerate"):
        libreface_alignment_quad(points)
    points[LEFT_EYE[0], 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        libreface_alignment_quad(points)


def test_dataset_au_geometry_follows_horizontal_augmentation(tmp_path: Path):
    image_root = tmp_path / "images"
    geometry_root = tmp_path / "geometry"
    image_root.mkdir()
    image = np.random.default_rng(7).integers(0, 256, (180, 320, 3), dtype=np.uint8)
    Image.fromarray(image).save(image_root / "sample.png")
    points = np.full((478, 3), 0.5, dtype=np.float32)
    points[list(LEFT_EYE), :2] = (.65, .35)
    points[list(RIGHT_EYE), :2] = (.35, .35)
    points[list(LIPS), :2] = (.5, .65)
    points[61, :2], points[291, :2] = (.4, .65), (.6, .65)
    save_geometry(geometry_from_landmarks(points, (320, 180)), geometry_root / "sample.npz")
    manifest = tmp_path / "splits.csv"
    write_manifest(manifest, [ImageRecord("sample.png", "train", -1, "unlabeled")])
    options = dict(
        root=image_root, manifest=manifest, split="train", geometry_root=geometry_root,
        include_au_geometry=True,
    )
    original = AnonymizationDataset(**options)[0]
    flipped = AnonymizationDataset(
        **options, augment=True, horizontal_flip_probability=1.0
    )[0]
    torch.testing.assert_close(flipped["image"], original["image"].flip(-1))
    np.testing.assert_allclose(
        flipped["au_quad"].numpy(), flip_alignment_quad(original["au_quad"].numpy(), 256)
    )
    torch.testing.assert_close(
        au_preprocess(flipped["image"][None], flipped["au_quad"][None]),
        au_preprocess(original["image"][None], original["au_quad"][None]).flip(-1),
        # Mirrored FP32 pixel coordinates can differ by a few ULPs at 256px.
        atol=1e-4, rtol=1e-4,
    )
    options["include_au_geometry"] = False
    assert "au_quad" not in AnonymizationDataset(**options)[0]


def test_au_target_is_detached_but_generated_pixels_receive_gradients(tmp_path, monkeypatch):
    teacher = _teacher(tmp_path, monkeypatch)
    trainer = _trainer(tmp_path, teacher, 1.0)
    original = torch.rand(3, 3, 64, 64, requires_grad=True)
    final = torch.rand(3, 3, 64, 64, requires_grad=True)
    states = {k: v.clone() for k, v in teacher.state_dict().items()}
    calls = []
    hook = teacher.register_forward_hook(
        lambda module, args, output: calls.append(output.requires_grad)
    )
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = trainer._au_loss(final, original, _quad(3))
    loss.backward()
    hook.remove()
    assert calls == [False, True]
    assert original.grad is None
    assert all(sample.norm() > 0 for sample in final.grad)
    assert torch.isfinite(final.grad).all()
    assert all(p.grad is None for p in teacher.parameters())
    assert all(torch.equal(v, states[k]) for k, v in teacher.state_dict().items())
    torch.testing.assert_close(
        trainer._au_loss(original, original, _quad(3)), torch.zeros(())
    )


def test_au_is_added_to_existing_losses_at_all_alpha_values(tmp_path, monkeypatch):
    trainer = _trainer(tmp_path, _teacher(tmp_path, monkeypatch), 2.0)
    original = torch.rand(3, 3, 64, 64)
    final = torch.rand_like(original, requires_grad=True)
    kwargs = dict(
        final=final, original=original, reconstruction_mask=torch.ones(3, 1, 64, 64),
        contour=torch.ones(3, 1, 64, 64), theta=torch.zeros(3, 2, 3),
        original_embedding=F.normalize(torch.randn(3, 3), dim=1),
        condition=F.normalize(torch.randn(3, 3), dim=1),
        alpha=torch.tensor([0., .5, 1.]), augment_adversarial=False, au_quad=_quad(3),
    )
    losses = trainer._generator_losses(**kwargs)
    au = losses["au"]
    teacher = trainer.au_teacher
    trainer.au_teacher = None
    trainer.loss_weights["au"] = 0.
    baseline = trainer._generator_losses(**kwargs)
    torch.testing.assert_close(losses["total"] - baseline["total"], 2 * au, atol=2e-6, rtol=1e-4)
    for name in ("adversarial", "identity", "expression", "reconstruction", "push"):
        torch.testing.assert_close(losses[name], baseline[name])
    au.backward()
    assert all(sample.norm() > 0 for sample in final.grad)
    trainer.au_teacher = teacher
    with pytest.raises(ValueError, match="au_quad"):
        trainer._au_loss(final, original, None)


def test_resume_requires_same_au_contract_and_restores_state(tmp_path, monkeypatch):
    teacher = _teacher(tmp_path, monkeypatch)
    trainer = _trainer(tmp_path, teacher, 1.0)
    trainer.global_step = 7
    path = tmp_path / "resume.pt"
    torch.save(trainer._checkpoint_state(2, {}), path)
    restored = _trainer(tmp_path, teacher, 1.0)
    restored.resume(path)
    assert restored.global_step == 7 and restored.start_epoch == 3
    for other in (_trainer(tmp_path), _trainer(tmp_path, teacher, 2.0)):
        with pytest.raises(ValueError, match="AU supervision differs"):
            other.resume(path)
    # A legacy checkpoint with the corrected ADA contract still resumes without AU.
    baseline = _trainer(tmp_path)
    state = baseline._checkpoint_state(1, {})
    del state["au_supervision"]
    torch.save(state, path)
    baseline.resume(path)
    with pytest.raises(ValueError, match="AU supervision differs"):
        trainer.resume(path)

