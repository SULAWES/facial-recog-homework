from dataclasses import asdict, replace

import pytest
import torch

from scripts.portrait_val.anon import motion
from scripts.portrait_val.dpp import adapter, fit, signals


def test_full_pool_order_is_exact_and_resumable():
    cfg = adapter.Config.load(adapter.CONFIG)
    a = fit.epoch_indices(cfg, 1)
    assert list(a.shape) == [2111, 12]
    assert a.flatten().sort().values.tolist() == list(range(768, 26100))
    assert not torch.equal(a, fit.epoch_indices(cfg, 2))
    assert torch.equal(a[403:], fit.epoch_indices(cfg, 1)[403:])
    for k, v in [("train", 10240), ("exponent", 1), ("semantic_floor", 0.7), ("local", 0)]:
        with pytest.raises(ValueError):
            replace(cfg, **{k: v})
    with pytest.raises(TypeError):
        adapter.Config(**asdict(cfg), typo=3)


def test_disagreement_affects_only_expression_terms():
    cfg = adapter.Config.load(adapter.CONFIG)
    raw = {k: torch.ones(2) for k in ("semantic", "au", "privacy", "motion", "stability")}
    raw["semantic"] *= cfg.semantic
    w = torch.tensor([0.75, 1.5])
    got = adapter.weighted(raw, torch.ones(2), torch.tensor([0.0, 1.0]), w, cfg)
    torch.testing.assert_close(got["semantic"] / w, torch.tensor([0.6, 0.36]))
    torch.testing.assert_close(got["au"] / w, torch.tensor([1.0, 1.18]))
    torch.testing.assert_close(got["geometry"] / w, torch.tensor([1.0, 1.4]) * cfg.local)
    for k in ("privacy", "motion", "stability"):
        torch.testing.assert_close(got[k], torch.ones(2))


def test_extended_condition_is_d_at_start_and_learns_new_columns():
    n = 8
    cfg = adapter.Config.load(adapter.CONFIG)
    old = motion.Adapter(torch.zeros(245), torch.ones(245), torch.ones(21, 3), cfg.width)
    torch.nn.init.normal_(old.net[-1].weight, std=0.01)
    b = {k: torch.rand(n) for k in adapter.TEACHER}
    b.update({
        k: torch.rand(n, len(signals.NAMES)) for k in ("action", "draft_action", "visible")
    })
    b.update(draft_presence=torch.ones(n), shape=torch.rand(n, 6), exp=torch.rand(n, 21, 3),
             t=torch.rand(n, 1, 3), rotation=torch.rand(n, 3, 3))
    for k, d in [("au", 12), ("logits", 7)]:
        b[k] = torch.rand(n, d)
        b["initial_" + k] = torch.rand(n, d)
    proxy = dict(kp=torch.rand(n, 21, 3), exp=torch.rand(n, 21, 3))
    model = adapter.expand(old, b, cfg.width)
    result = model.residual(b, proxy)
    torch.testing.assert_close(result, old(motion.condition(b, proxy)))
    result.sum().backward()
    assert model.net[0].weight.grad[:, 245:].abs().sum() > 0
    assert result.abs().max() < 1
