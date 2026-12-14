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


def test_strict_config_and_lr():
    from dataclasses import asdict

    from scripts.portrait_val.anon.objective import Config, schedule
    from scripts.portrait_val.anon.train import DEFAULT

    cfg = Config.load(DEFAULT)
    for change in (
        dict(width=0),
        dict(width=True),
        dict(temperature=float("nan")),
        dict(batch=9),
        dict(pool=".."),
        dict(privacy_margin=1),
        dict(bound_sigma=100),
    ):
        with pytest.raises(ValueError):
            Config(**{**asdict(cfg), **change})
    with pytest.raises(TypeError):
        Config(**asdict(cfg), unexpected=10)
    assert schedule(0, 300, 1) < schedule(15, 300, 1)
    assert schedule(299, 300, 1) == pytest.approx(0.1)


def test_losses_include_image_gradients_and_motion_stability():
    from scripts.portrait_val.anon.objective import Config, errors
    from scripts.portrait_val.anon.train import DEFAULT

    cfg = Config.load(DEFAULT)
    x = torch.rand(2, 3, 8, 8, requires_grad=True)
    feature = x.flatten(1)
    batch = dict(
        logits=torch.zeros(2, 7),
        au=torch.zeros(2, 12),
        id=torch.ones(2, 3),
        base=torch.zeros((2, 8, 8, 3), dtype=torch.uint8),
        alpha=torch.ones(2, 8, 8),
    )
    pred = dict(logits=feature[:, :7], au=feature[:, 7:19], id=feature[:, 19:22] + 0.4)
    rel = torch.ones(2, 45, requires_grad=True)
    result = errors(pred, batch, x, rel, torch.ones(12), cfg)
    for key in ("semantic", "au", "privacy", "stability"):
        assert torch.autograd.grad(result[key].mean(), x, retain_graph=True)[0].abs().sum() > 0
    result["total"].mean().backward()
    assert rel.grad.abs().sum() > 0 and torch.isfinite(x.grad).all()


def test_frozen_state_includes_buffers():
    from scripts.portrait_val.anon.motion import frozen_digest

    layer = torch.nn.BatchNorm1d(10).requires_grad_(False).eval()
    old = frozen_digest([layer])
    layer.running_mean.add_(1)
    assert old != frozen_digest([layer])
    layer.train()
    with pytest.raises(ValueError):
        frozen_digest([layer])


def test_resume_preserves_order_best_and_optimizer(tmp_path, monkeypatch):
    """Exercise the real checkpoint loop with a CPU toy objective and an interruption."""
    from dataclasses import replace
    from types import SimpleNamespace

    from scripts.portrait_val.anon import train
    from scripts.portrait_val.anon.objective import Config

    cfg = replace(Config.load(train.DEFAULT), train=16, internal=8, epochs=4, patience=2)
    monkeypatch.setattr(train, "contract", lambda cfg: dict(config=train.asdict(cfg)))
    monkeypatch.setattr(train, "commit", lambda: "fixed")
    monkeypatch.setattr(train.torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(train, "batch", lambda arrays, ix: ix.float())
    monkeypatch.setattr(train.motion, "frozen_digest", lambda modules: "frozen")
    monkeypatch.setattr(
        train, "validate", lambda cfg, root, e, *a: dict(total=float([8, 3, 2, 3, 4][e]))
    )

    def loss(renderer, model, teacher, b, scale, cfg):
        return dict(total=model((b[:, None] - 11) / 5).square().flatten()), None, None

    def run(root, resume):
        model = torch.nn.Linear(1, 1)
        model.weight.data.fill_(1)
        model.bias.data.fill_(0.5)
        train.fit(cfg, root, {}, SimpleNamespace(frozen=()), None, model, None, "frozen", resume)
        return train.load(root / "last.pt")

    monkeypatch.setattr(train, "losses", loss)
    for p in ("full", "restart"):
        folder = tmp_path / p
        folder.mkdir()
        (folder / "plan.json").write_text("{}")
    full = run(tmp_path / "full", False)

    def outage(*args):
        if (folder / "best.pt").is_file():
            raise OSError("interrupted")
        return loss(*args)

    monkeypatch.setattr(train, "losses", outage)
    with pytest.raises(OSError, match="interrupted"):
        run(folder, False)
    monkeypatch.setattr(train, "losses", loss)
    restarted = run(folder, True)
    assert restarted["epoch"] == 4 and restarted["steps"] == 8 and restarted["best_epoch"] == 2
    for key, value in full["model"].items():
        torch.testing.assert_close(value, restarted["model"][key], rtol=0, atol=0)
    best = train.load(folder / "best.pt")
    best["optimizer"]["state"][0]["step"] += 1
    torch.save(best, folder / "best.pt")
    with pytest.raises(ValueError, match="AdamW"):
        train.state_audit(folder)


def test_learning_curves_choose_first_trained_minimum():
    from scripts.portrait_val.anon.curves import selected

    def summary(total):
        return dict(total=total, vit=0.63, au_mae=0.03, cosine=0.3)

    history = [
        dict(epoch=i, internal=summary(t), train=summary(t))
        for i, t in enumerate((0.2, 0.5, 0.4, 0.4))
    ]
    assert selected(history) == 2
    with pytest.raises(ValueError):
        selected(history[1:])
    history[3]["train"]["vit"] = float("nan")
    with pytest.raises(ValueError):
        selected(history)


def test_replay_exact_single_driver_layout(monkeypatch):
    from scripts.portrait_val.anon import fusion, motion, render

    frame = torch.randint(0, 256, (256, 256, 3), dtype=torch.uint8)
    archived = frame.permute(2, 0, 1)[None].float() / 255
    batch = fusion.pixels(torch.stack([frame]))
    monkeypatch.setattr(motion.Renderer, "drive", lambda self, x: x)
    renderer = object.__new__(render.ReplayRenderer)
    same = renderer.drive(batch)
    torch.testing.assert_close(same, archived, rtol=0, atol=0, check_stride=True)
    with pytest.raises(ValueError, match="one driver"):
        renderer.drive(batch.expand(2, -1, -1, -1))
