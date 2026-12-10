"""Input visibility is an experiment contract, not a checkpoint-shape distinction."""

from copy import deepcopy
from pathlib import Path

import pytest
import torch
import yaml
from test_cgan_conditioning import samples, trainer_for_test
from torch.utils.data import DataLoader

from facial_recog.core.config import load_runtime_config, load_yaml
from facial_recog.models.anonymizer.cgan import ConditionalUNetGenerator
from facial_recog.models.anonymizer.protocol import (
    build_cgan_generator,
    conditioning_contract,
    evaluation_contract,
    render_cgan,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("mode", ["masked_rgb", "full_rgb"])
def test_inner_face_visibility_and_input_gradient(mode):
    torch.manual_seed(42)
    generator = ConditionalUNetGenerator(
        embedding_dim=3, condition_dim=8, base_channels=4, rgb_input=mode,
    )
    original = torch.rand(2, 3, 64, 64, requires_grad=True)
    mask = torch.zeros(2, 1, 64, 64)
    mask[:, :, 16:48, 16:48] = 1
    batch = dict(image=original, mask=mask, soft_mask=mask, contour=torch.zeros_like(mask))
    captured = []
    hook = generator.register_forward_pre_hook(lambda module, args: captured.append(args[0]))
    final = render_cgan(generator, batch, torch.randn(2, 3), align_color=False)
    hook.remove()
    expected = original if mode == "full_rgb" else original * (1 - mask)
    torch.testing.assert_close(captured[0], expected)
    torch.testing.assert_close(final * (1 - mask), original * (1 - mask))
    (final * mask).sum().backward()
    inside_gradient = (original.grad * mask).abs().sum()
    assert (inside_gradient > 0) if mode == "full_rgb" else (inside_gradient == 0)


def test_full_rgb_changes_no_trainable_parameters_or_initialization():
    config = load_runtime_config(ROOT / "configs/anonymizer/cgan_full_rgb_input.yaml", "cgan")
    masked = deepcopy(config)
    del masked["model"]["rgb_input"]
    torch.manual_seed(42)
    baseline = build_cgan_generator(masked)
    torch.manual_seed(42)
    candidate = build_cgan_generator(config)
    assert baseline.rgb_input == "masked_rgb" and candidate.rgb_input == "full_rgb"
    assert sum(p.numel() for p in candidate.parameters()) == 4568003
    assert baseline.state_dict().keys() == candidate.state_dict().keys()
    assert all(torch.equal(v, candidate.state_dict()[k]) for k, v in baseline.state_dict().items())
    kwargs = dict(expression_weight=12, expression_decay=config["losses"]["expression_decay"])
    old = conditioning_contract(12, "alpha_decay", evaluation_contract(config), **kwargs)
    new = conditioning_contract(
        12, "alpha_decay", evaluation_contract(config), rgb_input="full_rgb", **kwargs,
    )
    assert old["version"] == 2 and "rgb_input" not in old
    assert new == {**old, "version": 4, "rgb_input": "full_rgb"}


def test_train_validation_and_preview_receive_full_rgb_at_all_alphas(tmp_path):
    trainer = trainer_for_test(tmp_path, rgb_input="full_rgb")
    records = samples(3)
    # All-one masks make accidental masking immediately observable.
    seen = []
    hook = trainer.generator.register_forward_pre_hook(
        lambda module, args: seen.append(args[0].detach().clone())
    )
    trainer.run_train_epoch(DataLoader(records, batch_size=3))
    assert torch.equal(seen.pop(), torch.stack([r["image"] for r in records]))
    loader = DataLoader(records, batch_size=3)
    trainer.run_validation(loader)
    assert len(seen) == 3
    expected = torch.stack([r["image"] for r in records])
    assert all(torch.equal(rgb, expected) for rgb in seen)
    seen.clear()
    trainer.save_preview(loader, 1, count=3)
    assert len(seen) == 3 and all(torch.equal(rgb, expected) for rgb in seen)
    hook.remove()


@pytest.mark.parametrize("source,target", [("masked_rgb", "full_rgb"), ("full_rgb", "masked_rgb")])
def test_resume_rejects_input_mode_change_despite_identical_shapes(tmp_path, source, target):
    trainer = trainer_for_test(tmp_path / "source", rgb_input=source)
    path = tmp_path / "checkpoint.pt"
    torch.save(trainer._checkpoint_state(1, {}), path)
    incompatible = trainer_for_test(tmp_path / "target", rgb_input=target)
    with pytest.raises(ValueError, match="conditioning/evaluation"):
        incompatible.resume(path)


@pytest.mark.parametrize("value", ["full", "unknown", None, True, 1])
def test_invalid_rgb_input_fails_config_and_model(tmp_path, value):
    config = load_yaml(ROOT / "configs/anonymizer/cgan_full_rgb_input.yaml")
    config["model"]["rgb_input"] = value
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError):
        load_runtime_config(path, "cgan")
    with pytest.raises(ValueError):
        ConditionalUNetGenerator(rgb_input=value)


def test_full_rgb_rejects_legacy_validation_protocol(tmp_path):
    config = load_yaml(ROOT / "configs/anonymizer/cgan_alpha_v3_ada_statfix.yaml")
    config["model"]["rgb_input"] = "full_rgb"
    path = tmp_path / "legacy.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="shared evaluation"):
        load_runtime_config(path, "cgan")
