from types import SimpleNamespace

import pytest
import torch

from scripts.portrait_val.dpp import ablate, adapter


def test_internal_ablation_removes_exact_columns_without_mutating_parent():
    n = adapter.BASE + adapter.EXTRA
    model = SimpleNamespace(net=[torch.nn.Linear(n, 4)])
    before = model.net[0].weight.detach().clone()
    control = ablate.muted(model, adapter.BASE, n)
    torch.testing.assert_close(model.net[0].weight, before)
    torch.testing.assert_close(control.net[0].weight[:, :adapter.BASE], before[:, :adapter.BASE])
    assert not control.net[0].weight[:, adapter.BASE:].count_nonzero()
    with pytest.raises(ValueError):
        ablate.muted(model, 0, 10)
