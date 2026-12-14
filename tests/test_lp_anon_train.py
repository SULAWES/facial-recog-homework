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
