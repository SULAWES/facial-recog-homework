import numpy as np
import pytest
import torch

from scripts.portrait_val.dpp import mesh, signals


def test_disagreement_aligns_names_keeps_extras_and_requires_confidence():
    v = torch.zeros(4, 7)
    v[:, 2] = 1
    v[3] = 1 / 7
    p = torch.zeros(4, 9)
    p[0, 2] = p[1, 4] = p[3, 4] = 1
    p[2, 7:] = torch.tensor([0.4, 0.6])
    names = signals.CLASSES + signals.EXTRA
    info = signals.disagreement(v, p.flip(1), signals.CLASSES, names[::-1])
    torch.testing.assert_close(info["g"], torch.tensor([0.0, 1.0, 0.0, 0.0]), atol=1e-3, rtol=0)
    assert info["unknown"][2] == pytest.approx(0.6)
    assert info["contempt"][2] == pytest.approx(0.4)
    torch.testing.assert_close(info["plus7"].sum(1), torch.ones(4))
    with pytest.raises(ValueError, match="classes"):
        signals.disagreement(v, p, signals.CLASSES, names[:-1])


def test_frequency_weights_exclude_validation():
    p = torch.eye(7)[[3, 2, 3, 3, 3, 3, 3, 1, 6]]
    got = signals.class_weights(p, 2, 0.42)
    assert got[2:].mean() == pytest.approx(1)
    torch.testing.assert_close(got[2:], signals.class_weights(p[2:], 0, 0.42))
    assert got[-1] > got[3]


def landmarks():
    points = torch.rand((2, 478, 2), generator=torch.Generator().manual_seed(12)) * 20 + 118
    points[:, [33, 133, 362, 263]] = torch.tensor(
        [[80, 107], [113, 107], [143, 107], [176, 107]], dtype=torch.float
    )
    return points


def test_motion_invariant_to_scale_translation_and_roll_with_gradients():
    p = landmarks().requires_grad_(True)
    motion = signals.describe(p)
    assert motion.shape == (2, len(signals.NAMES))
    rot = torch.tensor([[0.8, -0.6], [0.6, 0.8]])
    torch.testing.assert_close(motion, signals.describe((p @ rot) * 1.31 - 13))
    offset = torch.linspace(0.005, 0.02, motion.shape[1])
    loss, _ = signals.local_error(motion, motion.detach() + offset, torch.ones_like(motion), 0.05)
    loss.sum().backward()
    assert torch.all(p.grad.isfinite())
    assert (p.grad[:, [159, 468, 336, 98, 291]].norm(dim=2) > 0).all()


def test_visibility_preserves_closure_masks_iris_and_occlusion():
    p = landmarks()
    theta = torch.eye(2, 3).repeat(2, 1, 1)
    image = torch.rand(2, 3, 256, 256)
    support = torch.full((2, 256, 256), 255)
    support[1] = 0
    motion = signals.describe(p)
    motion[:, 0] = 0
    weight = signals.reliability(p, torch.ones(2), motion, image, support, theta)
    assert weight[0, 0] > 0 and weight[0, 6] == weight[0, 8] == 0
    assert not weight[1].any() and weight.shape == motion.shape
    assert mesh.crop(image, theta).shape == image.shape
    with pytest.raises(ValueError, match="Invalid crop"):
        mesh.crop(image, theta[:1])
    assert np.all(np.asarray(signals.FLOORS) > 0)
