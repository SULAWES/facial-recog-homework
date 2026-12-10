from copy import deepcopy

import pytest
import torch
import torch.nn.functional as F
import yaml
from test_cgan_conditioning import samples, trainer_for_test
from test_cgan_inputs import ROOT
from torch.utils.data import DataLoader

from facial_recog.core.config import load_runtime_config, load_yaml
from facial_recog.models.anonymizer.cgan import ConditionalUNetGenerator
from facial_recog.models.anonymizer.protocol import build_cgan_generator, render_cgan


def test_gate_endpoints_preserve_deep_input_and_outer_skips():
    torch.manual_seed(42)
    base = ConditionalUNetGenerator(
        embedding_dim=3, condition_dim=8, base_channels=4, rgb_input="full_rgb",
    )
    gated = deepcopy(base)
    gated.skip_gate = "alpha_inner_face"
    rgb = torch.rand(2, 3, 64, 64, requires_grad=True)
    mask = torch.zeros(2, 1, 64, 64)
    mask[:, :, 16:48, 16:48] = 1
    batch = dict(image=rgb, mask=mask, soft_mask=mask, contour=torch.zeros_like(mask))
    condition = torch.randn(2, 3)
    observed = [[], []]
    handles = []
    for index, model in enumerate((base, gated)):
        for name in ("up1", "up2", "up3", "up4"):
            handles.append(getattr(model, name).register_forward_pre_hook(
                lambda m, args, index=index: observed[index].append(args[2])
            ))
    expected = render_cgan(base, batch, condition, align_color=False)
    zero = render_cgan(gated, batch, condition, align_color=False, alpha=torch.zeros(2))
    assert torch.equal(expected, zero)
    observed[1].clear()
    deep = []
    handles.append(gated.bottleneck.register_forward_hook(lambda m, args, out: deep.append(out)))
    render_cgan(gated, batch, condition, align_color=False, alpha=torch.ones(2))
    assert len(observed[0]) == len(observed[1]) == 4
    for raw, actual in zip(*observed, strict=True):
        region = F.interpolate(mask, size=raw.shape[-2:], mode="bilinear",
                               align_corners=False, antialias=True)
        assert torch.equal(actual, raw * (1 - region))
        assert torch.equal(actual[region.expand_as(raw) == 0], raw[region.expand_as(raw) == 0])
        assert torch.count_nonzero(actual[region.expand_as(raw) == 1]) == 0
    deep[0].square().sum().backward()
    assert (rgb.grad * mask).abs().sum() > 0
    for h in handles:
        h.remove()


def test_gate_changes_no_parameters_or_seed_initialization():
    config = load_runtime_config(ROOT / "configs/anonymizer/cgan_full_rgb_gated_skips.yaml", "cgan")
    old = deepcopy(config)
    del old["model"]["skip_gate"]
    torch.manual_seed(42)
    baseline = build_cgan_generator(old)
    torch.manual_seed(42)
    candidate = build_cgan_generator(config)
    assert sum(p.numel() for p in candidate.parameters()) == 4568003
    assert all(torch.equal(v, candidate.state_dict()[k]) for k, v in baseline.state_dict().items())


def test_training_validation_and_preview_pass_alpha(tmp_path):
    trainer = trainer_for_test(tmp_path, rgb_input="full_rgb", skip_gate="alpha_inner_face")
    records = samples(3)
    seen = []
    handle = trainer.generator.register_forward_pre_hook(
        lambda m, args, kwargs: seen.append((args[0].clone(), kwargs["alpha"].clone())),
        with_kwargs=True,
    )
    loader = DataLoader(records, batch_size=3)
    trainer.run_train_epoch(loader)
    assert len(seen) == 1 and seen[0][1].shape == (3,)
    seen.clear()
    trainer.run_validation(loader)
    trainer.save_preview(loader, 1, count=3)
    expected = torch.stack([r["image"] for r in records])
    assert len(seen) == 6
    for (rgb, alpha), level in zip(seen, [0., .5, 1.] * 2, strict=True):
        assert torch.equal(rgb, expected)
        assert torch.equal(alpha, torch.full((3,), level))
    handle.remove()


@pytest.mark.parametrize(
    "source,target", [("none", "alpha_inner_face"), ("alpha_inner_face", "none")],
)
def test_resume_rejects_skip_gate_change(tmp_path, source, target):
    trainer = trainer_for_test(tmp_path / "source", rgb_input="full_rgb", skip_gate=source)
    path = tmp_path / "checkpoint.pt"
    torch.save(trainer._checkpoint_state(1, {}), path)
    other = trainer_for_test(tmp_path / "target", rgb_input="full_rgb", skip_gate=target)
    with pytest.raises(ValueError, match="conditioning/evaluation"):
        other.resume(path)


@pytest.mark.parametrize("value", ["all", None, True, 1])
def test_invalid_gate_rejected_by_schema_and_model(tmp_path, value):
    config = load_yaml(ROOT / "configs/anonymizer/cgan_full_rgb_gated_skips.yaml")
    config["model"]["skip_gate"] = value
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError):
        load_runtime_config(path, "cgan")
    with pytest.raises(ValueError):
        ConditionalUNetGenerator(rgb_input="full_rgb", skip_gate=value)


def test_gate_requires_full_rgb(tmp_path):
    config = load_yaml(ROOT / "configs/anonymizer/cgan_full_rgb_gated_skips.yaml")
    config["model"]["rgb_input"] = "masked_rgb"
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="full RGB"):
        load_runtime_config(path, "cgan")
    with pytest.raises(ValueError, match="full RGB"):
        ConditionalUNetGenerator(skip_gate="alpha_inner_face")


@pytest.mark.parametrize("alpha", [None, torch.ones(2, 1), torch.tensor([float("nan"), 0.]),
                                  torch.tensor([1.1, 0.]), torch.tensor([-.1, 0.])])
def test_gate_rejects_missing_or_invalid_alpha(alpha):
    model = ConditionalUNetGenerator(
        embedding_dim=3, condition_dim=8, base_channels=4,
        rgb_input="full_rgb", skip_gate="alpha_inner_face",
    )
    mask = torch.ones(2, 1, 64, 64)
    with pytest.raises(ValueError, match="alpha"):
        model(torch.rand(2, 3, 64, 64), mask, mask, torch.rand(2, 3), alpha=alpha)
