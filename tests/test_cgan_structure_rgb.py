from copy import deepcopy
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import yaml
from test_cgan_conditioning import samples, trainer_for_test
from torch.utils.data import DataLoader

from facial_recog.core.config import load_runtime_config, load_yaml
from facial_recog.models.anonymizer.cgan import StructureRGBBottleneckGenerator
from facial_recog.models.anonymizer.protocol import build_cgan_generator, render_cgan

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/anonymizer/cgan_structure_rgb_bottleneck.yaml"


def test_four_ungated_structure_skips_and_rgb_only_bottleneck_at_alpha_one():
    torch.manual_seed(42)
    model = StructureRGBBottleneckGenerator(
        embedding_dim=3, condition_dim=8, base_channels=2, rgb_semantic_channels=2,
    )
    rgb = torch.rand(2, 3, 256, 256, requires_grad=True)
    mask = torch.zeros(2, 1, 256, 256)
    mask[:, :, 48:208, 48:208] = 1
    contour = (torch.rand_like(mask) * mask).requires_grad_()
    batch = dict(image=rgb, mask=mask, soft_mask=mask, contour=contour)
    skips, deep = [], []
    hooks = [getattr(model, name).register_forward_pre_hook(
        lambda module, args: skips.append(args[2]),
    ) for name in ("up1", "up2", "up3", "up4")]
    hooks.append(model.bottleneck_style.register_forward_pre_hook(
        lambda module, args: deep.append(args[0]),
    ))
    condition, au = torch.randn(2, 3), torch.randn(2, 12)
    render_cgan(model, batch, condition, align_color=False, au_condition=au, alpha=torch.ones(2))
    assert [v.shape[-1] for v in skips] == [16, 32, 64, 128]
    assert deep[0].shape[-2:] == (8, 8)
    for skip in skips:
        rgb_grad, contour_grad = torch.autograd.grad(
            skip.square().mean(), (rgb, contour), retain_graph=True,
        )
        assert torch.count_nonzero(rgb_grad * mask) == 0
        assert (rgb_grad * (1 - mask)).abs().sum() > 0
        assert (contour_grad * mask).abs().sum() > 0
    deep_grad = torch.autograd.grad(deep[0].square().mean(), rgb)[0]
    assert (deep_grad * mask).abs().sum() > 0
    previous = [value.detach().clone() for value in skips]
    skips.clear()
    for alpha in (0., .5):
        render_cgan(model, batch, condition, align_color=False,
                    au_condition=au, alpha=torch.full((2,), alpha))
        assert all(torch.equal(a, b) for a, b in zip(previous, skips, strict=True))
        skips.clear()
    for hook in hooks:
        hook.remove()


def test_copied_original_has_strictly_positive_mid_alpha_push(tmp_path):
    trainer = trainer_for_test(
        tmp_path, structure_rgb=True, push_mode="continuous_linear",
        selection_metric="non_adv_total",
    )
    batch = next(iter(DataLoader(samples(2), batch_size=2)))
    original = batch["image"]
    source = trainer.auxiliary_encoder(original, batch["aux_theta"])
    for alpha, expected in ((0., 0.), (.5, .325), (1., .65)):
        result = trainer._generator_losses(
            original, original, batch["mask"], batch["contour"], batch["aux_theta"],
            source, source, torch.full((2,), alpha), augment_adversarial=False,
            au_quad=batch["au_quad"], au_target=trainer._au_target(batch),
        )
        assert result["push"].item() == pytest.approx(expected, abs=1e-6)
        assert result["push_upper_bound"].item() == pytest.approx(1 - .65 * alpha)
        if alpha > 0:
            assert result["push"].item() > 0
            assert result["expression"].item() == result["reconstruction"].item() == 0


def test_non_adversarial_metric_is_invariant_to_discriminator_shift(tmp_path):
    trainer = trainer_for_test(
        tmp_path, structure_rgb=True, push_mode="continuous_linear",
        selection_metric="non_adv_total",
    )
    b = next(iter(DataLoader(samples(2), batch_size=2)))
    final = torch.rand_like(b["image"], requires_grad=True)
    source = trainer.auxiliary_encoder(b["image"], b["aux_theta"])

    def evaluate():
        return trainer._generator_losses(
            final, b["image"], b["mask"], b["contour"], b["aux_theta"], source,
            F.normalize(torch.rand_like(source), dim=1), torch.full((2,), .5),
            augment_adversarial=False, au_quad=b["au_quad"], au_target=trainer._au_target(b),
        )

    torch.manual_seed(9)
    before = evaluate()
    with torch.no_grad():
        trainer.discriminator.bias.add_(100.)
    torch.manual_seed(9)
    after = evaluate()
    assert torch.equal(before["non_adv_total"], after["non_adv_total"])
    assert after["total"].item() == pytest.approx(before["total"].item() - 100., abs=2e-5)
    assert before["non_adv_total"].item() == pytest.approx(sum(
        trainer.loss_weights[k] * before[k].item()
        for k in ("identity", "reconstruction", "push", "au")
    ) + before["expression_weighted"].item())
    # An anonymous-only batch has a disconnected constant-zero Sobel term.
    assert before["expression_weighted"].item() == 0
    assert not before["expression_weighted"].requires_grad


def test_separated_paths_run_train_validation_preview_and_resume(tmp_path):
    kwargs = dict(
        structure_rgb=True, push_mode="continuous_linear", selection_metric="non_adv_total",
    )
    trainer = trainer_for_test(tmp_path, **kwargs)
    loader = DataLoader(samples(3), batch_size=3)
    trainer.run_train_epoch(loader)
    report = trainer.run_validation(loader)
    trainer.save_preview(loader, 1, count=3)
    assert report["samples"] == 9
    for alpha in ("0.5", "1.0"):
        assert report["by_alpha"][alpha]["expression"] == 0
        assert report["by_alpha"][alpha]["reconstruction"] == 0
    assert trainer.generator.rgb_encoder[0].block[0].weight.grad.abs().sum() > 0
    assert trainer.generator.down1.block[0].weight.grad.abs().sum() > 0
    path = tmp_path / "state.pt"
    torch.save(trainer._checkpoint_state(1, {}), path)
    trainer_for_test(tmp_path / "compatible", **kwargs).resume(path)
    with pytest.raises(ValueError, match="conditioning/evaluation"):
        trainer_for_test(tmp_path / "old", rgb_input="full_rgb").resume(path)


def test_parameter_increase_and_factory_contract():
    config = load_runtime_config(CONFIG, "cgan")
    model = build_cgan_generator(config)
    count = sum(p.numel() for p in model.parameters())
    assert 4568003 < count < 4568003 * 1.15
    assert model.au_dim == 12 and model.skip_gate == "none" and model.rgb_input == "full_rgb"
    assert model.rgb_semantic_channels == 16


@pytest.mark.parametrize("section,key,value", [
    ("model", "rgb_semantic_channels", 0),
    ("model", "rgb_semantic_channels", True),
    ("model", "rgb_input", "masked_rgb"),
    ("model", "skip_gate", "alpha_inner_face"),
    ("losses", "expression_scope", "all"),
    ("losses", "push_mode", "endpoint"),
    ("training", "selection_metric", "total"),
])
def test_separated_config_rejects_unsafe_combinations(tmp_path, section, key, value):
    config = load_yaml(CONFIG)
    config[section][key] = value
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError):
        load_runtime_config(path, "cgan")


@pytest.mark.parametrize("change", ["unknown", "missing", "late", "ratio", "nan"])
def test_gate_schema_fails_closed(tmp_path, change):
    config = deepcopy(load_yaml(CONFIG))
    gate = config["training"]["diagnostic_gate"]
    if change == "unknown":
        gate["ignore_failure"] = True
    elif change == "missing":
        del config["training"]["diagnostic_gate"]
    elif change == "late":
        gate["epoch"] = 30
    elif change == "ratio":
        gate["max_high_au_ratio"] = .9
    else:
        gate["max_high_au_ratio"] = float("nan")
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError):
        load_runtime_config(path, "cgan")
