import numpy as np
import pytest
import torch

from scripts.portrait_val.anon.pool import balanced
from scripts.portrait_val.anon.teachers import crop_box


def test_cohort_selection():
    y = np.array([1, 2, 1, 1, 1, 3, 2, 2, 2, 3, 4, 0, 0, 1])
    ix = balanced(y, 9)
    assert np.bincount(y[ix]).tolist() == [2, 2, 2, 2, 1]
    assert len(set(ix)) == 9 and np.all(ix[1:] > ix[:-1])
    with pytest.raises(ValueError):
        balanced(y, 15)


def test_teacher_box_centres_and_gradient():
    x = torch.arange(256).float()[None, None, None, :].expand(2, 3, 256, 256).requires_grad_()
    box = torch.tensor([[10, 15, 210, 215], [40, 20, 120, 70]])
    z = crop_box(x, box, 224)
    torch.testing.assert_close(z.mean((1, 2, 3)), torch.tensor([109.5, 79.5]))
    z.sum().backward()
    assert x.grad.abs().sum() > 0 and x.grad[:, :, :5].abs().sum() == 0


def test_absolute_pose_and_learned_limits():
    from scripts.portrait_val.adapter import motion_mask
    from scripts.portrait_val.anon.motion import Adapter, absolute

    src, proxy = torch.randn(2, 21, 3), torch.randn(2, 21, 3)
    mask = motion_mask()
    base = absolute(src, proxy)
    assert torch.equal(base[:, mask], src[:, mask])
    assert torch.equal(base[:, ~mask], proxy[:, ~mask])
    net = Adapter(torch.zeros(10), torch.ones(10), torch.ones(21, 3) * 0.015, 32)
    x = torch.randn(2, 10)
    assert torch.equal(net(x) + base, base)
    net(x).sum().backward()
    assert net.net[-1].bias.grad.abs().sum() > 0
    opt = torch.optim.SGD(net.parameters(), lr=10)
    opt.step()
    delta = net(x)
    assert (delta.abs() <= 0.015).all() and torch.count_nonzero(delta) == 90
    assert torch.equal((base + delta)[:, ~mask], proxy[:, ~mask])


def test_pixel_centre_projection_and_backprop():
    from scripts.portrait_val.anon.motion import project

    x = torch.arange(512).float()[None, None, None, :].expand(1, 3, 512, 512).requires_grad_()
    m = torch.tensor([[[2.0, 0.0, 0.5], [0.0, 2.0, 0.5]]])
    y = project(x, m)
    torch.testing.assert_close(y[0, 0, 100, 1:-1], torch.arange(1, 255).float() * 2 + 0.5)
    y.mean().backward()
    torch.testing.assert_close(x.grad.sum(), torch.tensor(1.0))


def test_fixed_bank_map():
    from scripts.portrait_val.anon.motion import locked_map

    a = np.array([[0.4, 0, 25], [0, 0.4, 78]])
    m = locked_map({"A": {"mapping": a}}, a)
    np.testing.assert_allclose(m, np.eye(2, 3), atol=1e-5)
