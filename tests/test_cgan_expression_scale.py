from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from test_cgan_conditioning import trainer_for_test
from test_spatial_au import face_geometry
from torch import nn
from torch.utils.data import DataLoader

from facial_recog.core.config import load_runtime_config
from facial_recog.datasets.anonymizer import AnonymizationDataset
from facial_recog.datasets.manifest import ImageRecord, write_manifest
from facial_recog.models.anonymizer import guidance
from facial_recog.models.anonymizer.cgan import ConditionalUNetGenerator, spherical_interpolate
from facial_recog.models.anonymizer.guidance import (
    ExpressionGuidance,
    build_guidance,
    eye_mouth_loss,
    locked_rgb_crop,
)
from facial_recog.models.anonymizer.protocol import (
    build_cgan_generator,
    configured_contract,
    render_cgan,
    verify_guided_checkpoint,
)
from facial_recog.preprocessing.face_geometry import organ_condition, save_geometry

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/anonymizer/cgan_expression_scale.yaml"


def settings():
    return load_runtime_config(CONFIG, "cgan")


class FakeViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3, 7)
        self.seen = []

    def forward(self, pixels):
        self.seen.append((len(pixels), torch.is_grad_enabled()))
        return SimpleNamespace(logits=self.proj(pixels.mean((-2, -1))))


class FakeGlint(nn.Module):
    def forward(self, pixels, return_id512):
        assert return_id512 and pixels.shape[1:] == (3, 112, 112)
        return pixels.mean((-2, -1))


def sample():
    mask = torch.zeros(1, 256, 256)
    mask[:, 20:220, 20:220] = 1
    return {
        "image": torch.rand(3, 256, 256) * 0.7,
        "mask": mask, "soft_mask": mask, "au_quad": torch.zeros(4, 2),
        "contour": torch.ones_like(mask), "organs": torch.rand(3, 256, 256),
        "face_box": torch.tensor([13, 19, 192, 227], dtype=torch.float32),
        "aux_theta": torch.eye(2, 3), "path": "sample.png",
    }


@pytest.mark.parametrize(("key", "value"), [
    ("eye_mouth_weight", -1), ("eye_mouth_weight", 0), ("eye_mouth_weight", True),
    ("eye_mouth_weight", float("inf")), ("eye_mouth_weight", float("nan")),
    ("temperature", 0), ("privacy_power", -1), ("privacy_margin", 1),
    ("privacy_margin", float("nan")), ("privacy_margin", True),
    ("recovery_weight", 0), ("distillation_weight", float("inf")),
    ("privacy_weight", False), ("unknown", 1), ("vit_dir", " "), ("glint_root", None),
])
def test_invalid_guidance_settings(tmp_path, key, value):
    config = settings()
    config["guidance"][key] = value
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="guidance"):
        load_runtime_config(path, "cgan")


@pytest.mark.parametrize(("section", "key", "value"), [
    ("model", "generator", "conditional_unet_adain_au"),
    ("model", "rgb_input", "full_rgb"), ("data", "canvas_size", [128, 128]),
    ("training", "selection_metric", "total"), ("losses", "expression_scope", "alpha_zero"),
    ("aux_identity", "embedding_dim", 128),
])
def test_guidance_requires_matching_contract(tmp_path, section, key, value):
    config = settings()
    config[section][key] = value
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError):
        load_runtime_config(path, "cgan")


def test_locked_box_and_organ_flip_in_canvas_space(tmp_path):
    g = replace(face_geometry(), face_box=np.array([30, 18, 240, 153]))
    save_geometry(g, tmp_path / "geometry/sample.npz")
    Image.new("RGB", (320, 180), (10, 20, 90)).save(tmp_path / "sample.png")
    write_manifest(tmp_path / "splits.csv", [ImageRecord("sample.png", "train", 0, "x")])
    args = dict(
        root=tmp_path, manifest=tmp_path / "splits.csv", split="train",
        geometry_root=tmp_path / "geometry", include_expression_guidance=True,
    )
    standard = AnonymizationDataset(**args)[0]
    flip = AnonymizationDataset(**args, augment=True, horizontal_flip_probability=1.0)[0]
    assert standard["face_box"].tolist() == [24, 26, 192, 218]
    assert flip["face_box"].tolist() == [64, 26, 232, 218]
    np.testing.assert_equal(standard["organs"].numpy(), organ_condition(g, (256, 256)))
    assert standard["contour"].shape == (1, 256, 256)
    for key in ("organs", "mask", "contour"):
        torch.testing.assert_close(standard[key].flip(-1), flip[key])
    with pytest.raises(ValueError, match="single-channel"):
        AnonymizationDataset(**args, organ_condition_size=(512, 512))


def test_crop_is_antialiased_and_independent_of_context():
    x = torch.rand(2, 3, 256, 256, requires_grad=True)
    boxes = torch.tensor([[0, 0, 256, 256], [30, 60, 150, 210]])
    result = locked_rgb_crop(x, boxes)
    expected = torch.nn.functional.interpolate(
        x[:1], 224, mode="bilinear", align_corners=False, antialias=True,
    )
    torch.testing.assert_close(result[:1], expected)
    result[1].sum().backward()
    assert x.grad[1, :, 60:210, 30:150].sum() > 0
    x.grad[1, :, 60:210, 30:150].zero_()
    assert torch.count_nonzero(x.grad) == 0
    with pytest.raises(ValueError, match="box"):
        locked_rgb_crop(x[:1], torch.tensor([[1, 1, 1, 256]]))


def test_guidance_frozen_and_differentiable_at_final_pixels():
    cfg = settings()["guidance"]
    aux = ExpressionGuidance(cfg, FakeViT(), FakeGlint()).train()
    assert all(not m.training for m in aux.modules())
    assert not any(p.requires_grad for p in aux.parameters())
    batch = next(iter(DataLoader([sample()] * 3, batch_size=3)))
    batch["image"].requires_grad_()
    aux.prepare(batch)
    for key in ("emotion", "glint_original"):
        assert not batch[key].requires_grad
    generated = (batch["image"].detach() * 0.5).requires_grad_()
    losses = aux.losses(generated, batch, torch.tensor([0.0, 0.5, 1.0]))
    floor = cfg["privacy_margin"]
    mid = floor + (1 - floor) * 0.5 ** cfg["privacy_power"]
    assert losses["glint_bound"].item() == pytest.approx((1 + mid + floor) / 3)
    assert losses["glint_push"] > 0 and losses["glint_violation"] == pytest.approx(2/3)
    expected = (cfg["distillation_weight"] * losses["emotion_kl"]
                + cfg["privacy_weight"] * losses["glint_push"]
                + cfg["recovery_weight"] * losses["glint_recovery"])
    torch.testing.assert_close(losses["guidance_weighted"], expected)
    for key in ("emotion_kl", "glint_push", "glint_recovery"):
        grad = torch.autograd.grad(losses[key], generated, retain_graph=True)[0]
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
        if key == "glint_push":
            assert grad[0].abs().sum() == 0
        if key == "glint_recovery":
            assert grad[1:].abs().sum() == 0
    losses["guidance_weighted"].backward()
    assert batch["image"].grad is None and all(p.grad is None for p in aux.parameters())


def test_inference_skips_second_recognizer_and_checks_asset_hash(tmp_path, monkeypatch):
    config = settings()
    (tmp_path / "config.json").write_text("invalid")
    with pytest.raises(ValueError, match="SHA-256"):
        guidance._checked(tmp_path / "config.json", guidance.VIT_CONFIG)
    monkeypatch.setattr(guidance, "_load_vit", lambda p: FakeViT())
    monkeypatch.setattr(guidance, "_load_glint", lambda p: pytest.fail("training-only teacher"))
    before = torch.random.get_rng_state().clone()
    aux = build_guidance(config, tmp_path, torch.device("cpu"), training=False)
    assert torch.equal(torch.random.get_rng_state(), before)
    batch = next(iter(DataLoader([sample()], batch_size=1)))
    aux.prepare(batch)
    assert "emotion" in batch and "glint_original" not in batch
    assert build_guidance({}, tmp_path, torch.device("cpu"), training=True) is None


def test_masked_rgb_and_distinct_guidance_inputs():
    generator = ConditionalUNetGenerator(
        embedding_dim=3, condition_dim=16, base_channels=4, au_dim=12, expression_scale=True,
    )
    batch = next(iter(DataLoader([sample()], batch_size=1)))
    batch["image"].requires_grad_()
    batch["organs"].requires_grad_()
    batch["emotion"] = torch.ones(1, 7) / 7
    condition = torch.randn(1, 3)
    au = torch.rand(1, 12)
    captured = []
    hook = generator.expression_condition.register_forward_pre_hook(
        lambda m, args: captured.append(args[0].clone())
    )
    result = render_cgan(
        generator, batch, condition, align_color=False, au_condition=au, alpha=torch.ones(1),
    )
    hook.remove()
    torch.testing.assert_close(captured[0], torch.cat([au, batch["emotion"], torch.ones(1, 1)], 1))
    (result * batch["mask"]).mean().backward()
    assert (batch["image"].grad * batch["mask"]).abs().sum() == 0
    assert batch["organs"].grad.abs().sum() > 0
    for block in (generator.up1, generator.up2, generator.up3, generator.up4):
        assert block.refinement[0].weight.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="alpha"):
        render_cgan(generator, batch, condition, align_color=False, au_condition=au)
    del batch["emotion"]
    with pytest.raises(ValueError, match="emotion"):
        render_cgan(generator, batch, condition, align_color=False, au_condition=au)


@pytest.mark.parametrize("use_band,push_mode", [
    (False, "endpoint"), (True, "endpoint"), (True, "condition_cosine"),
])
def test_train_val_resume_and_native_contract(tmp_path, use_band, push_mode):
    config = settings()
    config["losses"]["push_mode"] = push_mode
    cfg = config["guidance"]
    if use_band:
        cfg["eye_mouth_weight"] = 2.5
    config["model"]["generator_base_channels"] = 4
    assert build_cgan_generator(config).expression_scale
    aux = ExpressionGuidance(cfg, FakeViT(), FakeGlint())
    opts = dict(expression_scale=True, expression_scope="alpha_decay",
                expression_decay=config["losses"]["expression_decay"],
                selection_metric="non_adv_total", push_mode=push_mode)
    trainer = trainer_for_test(tmp_path, guidance=aux, **opts)
    assert trainer.conditioning == configured_contract(config)
    loader = DataLoader([sample(), sample()], batch_size=2)
    train = trainer.run_train_epoch(loader)
    assert train["guidance_weighted"] > 0
    assert ("eye_mouth" in train) == use_band
    if use_band:
        assert 0 < train["eye_mouth"] < 2
        assert trainer.conditioning["guidance"]["eye_mouth_weight"] == 2.5
        assert "eye_mouth" in trainer.conditioning["guidance"]
        assert train["guidance_weighted"] == pytest.approx(
            2.5 * train["eye_mouth"] + 1.5 * train["emotion_kl"]
            + 8 * train["glint_push"] + 2 * train["glint_recovery"]
        )
    assert train["total"] == pytest.approx(train["non_adv_total"] + train["adversarial"])
    aux.vit.seen.clear()
    val = trainer.run_validation(loader)
    assert aux.vit.seen == [(2, False)] * 4  # source once, three final renders
    assert val["by_alpha"]["0.0"]["glint_push"] == 0
    assert val["by_alpha"]["0.5"]["glint_recovery"] == 0
    assert val["by_alpha"]["1.0"]["glint_recovery"] == 0
    for metrics in val["by_alpha"].values():
        assert ("eye_mouth" in metrics) == use_band
        assert ("push_upper_bound" in metrics) == (push_mode == "condition_cosine")
    if push_mode == "condition_cosine":
        zero = val["by_alpha"]["0.0"]
        assert zero["push_upper_bound"] == pytest.approx(1.0)
        assert zero["push"] == zero["push_violation_fraction"] == 0
        config["losses"]["push_weight"] *= 2
        assert trainer.conditioning != configured_contract(config)
    trainer.save_preview(loader, 1)
    checkpoint = tmp_path / "state.pt"
    metadata = {"experiment": config["experiment"]}
    state = trainer._checkpoint_state(1, metadata)
    assert state["metadata"]["adversarial_weight"] == 1.0
    assert "adversarial_weight" not in metadata
    torch.save(state, checkpoint)
    restored = trainer_for_test(tmp_path, guidance=aux, **opts)
    restored.resume(checkpoint, experiment=config["experiment"])
    with pytest.raises(ValueError, match="experiment"):
        restored.resume(checkpoint, experiment="different-trial")
    with pytest.raises(ValueError, match="adversarial weight"):
        verify_guided_checkpoint(state, config["experiment"], 2.0)
    verify_guided_checkpoint({"metadata": metadata}, config["experiment"], 1.0)
    with pytest.raises(ValueError, match="experiment"):
        verify_guided_checkpoint({"metadata": metadata}, "different-trial", 1.0)
    override = {"eye_mouth_weight": 1.0} if use_band else {"privacy_margin": 0.1}
    other = ExpressionGuidance({**cfg, **override}, FakeViT(), FakeGlint())
    with pytest.raises(ValueError, match="conditioning"):
        trainer_for_test(tmp_path, guidance=other, **opts).resume(checkpoint)
    if push_mode == "condition_cosine":
        with pytest.raises(ValueError, match="conditioning"):
            previous = trainer_for_test(tmp_path, guidance=aux, **{**opts, "push_mode": "endpoint"})
            previous.resume(checkpoint)


@pytest.mark.parametrize("mode,weight", [
    ("condition_cosine", 0), ("condition_cosine", True), ("condition_cosine", -1),
    ("condition_cosine", float("inf")), ("typo", 1),
])
def test_invalid_identity_objective(tmp_path, mode, weight):
    config = settings()
    config["losses"].update(push_mode=mode, push_weight=weight)
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="push"):
        load_runtime_config(path, "cgan")
    with pytest.raises(ValueError, match="push"):
        configured_contract(config)


def test_condition_cosine_rejects_unrelated_generators(tmp_path):
    config = load_runtime_config(CONFIG.with_name("cgan_alpha_v8_capacity64.yaml"), "cgan")
    config["losses"]["push_mode"] = "condition_cosine"
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="Condition cosine"):
        load_runtime_config(path, "cgan")
    with pytest.raises(ValueError, match="Condition cosine"):
        configured_contract(config)


def test_condition_push_uses_individual_slerp_targets_and_batch_mean(tmp_path):
    config = settings()
    trainer = trainer_for_test(
        tmp_path, expression_scale=True, expression_scope="alpha_decay",
        expression_decay=config["losses"]["expression_decay"], selection_metric="non_adv_total",
        push_mode="condition_cosine",
        guidance=ExpressionGuidance(config["guidance"], FakeViT(), FakeGlint()),
    )
    batch = next(iter(DataLoader([sample()] * 5, batch_size=5)))
    au = trainer._prepare_targets(batch)
    source = torch.tensor([[1., 0., 0.]]).repeat(5, 1)
    proxy = torch.tensor([
        [0., 1., 0.], [0., 1., 0.], [.6, .8, 0.], [-.6, .8, 0.], [.6, .8, 0.],
    ])
    alpha = torch.tensor([0., .5, 1., 1., 1.])
    target = spherical_interpolate(source, proxy, alpha).requires_grad_()
    rgb = torch.tensor([[.8, .6, 0.]] * 4 + [[.3, .4, .8]])
    final = rgb[:, :, None, None].expand(-1, -1, 256, 256).clone().requires_grad_()
    result = trainer._generator_losses(
        final, batch["image"], batch["mask"], batch["contour"], batch["aux_theta"],
        source, target, alpha, augment_adversarial=False,
        au_quad=batch["au_quad"], au_target=au, guidance_batch=batch,
    )
    bound = 0.5 ** 0.5
    assert result["push_upper_bound"] == pytest.approx((1 + bound + .6 + 0 + .6) / 5)
    assert result["push_violation_fraction"] == pytest.approx(3 / 5)
    assert result["push"].item() == pytest.approx((.8 - bound + .2 + .8) / 5, abs=1e-6)
    result["push"].backward()
    assert target.grad is None
    assert (final.grad.abs().sum((1, 2, 3)) > 0).tolist() == [False, True, True, True, False]


def test_eye_mouth_matches_independent_filters_and_per_image_reduction():
    def band(rgb):
        x = rgb.detach().permute(1, 2, 0).numpy()
        y = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
        return cv2.GaussianBlur(y, (7, 7), 1.0) - cv2.GaussianBlur(y, (43, 43), 7.0)

    rng = torch.Generator().manual_seed(42)
    source = torch.rand(3, 3, 256, 256, generator=rng, requires_grad=True)
    result = torch.rand(3, 3, 256, 256, generator=rng, requires_grad=True)
    organs = torch.zeros_like(source)
    organs[:, 0] = 1  # brows alone must never activate this objective
    organs[:2, 1, 110, 63:184] = 0.05
    organs[:2, 2, 170, 77:129] = 1
    mask = torch.ones_like(source[:, :1])
    mask[1, :, 150:] = 0
    scores = []
    for i in range(len(source)):
        a, b = band(result[i]), band(source[i])
        regional = []
        for plane in organs[i, 1:]:
            support = cv2.dilate(plane.numpy(), np.ones((13, 13), np.uint8)) > 0
            support &= mask[i, 0].numpy() > 0
            if support.any():
                error = np.mean((a[support] - b[support]) ** 2)
                energy = np.mean(a[support] ** 2 + b[support] ** 2)
                regional.append(error / (energy + 0.01**2))
        scores.append(np.mean(regional) if regional else 0)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        value = eye_mouth_loss(result, source, organs, mask)
    assert value.dtype == torch.float32
    assert value.item() == pytest.approx(np.mean(scores), abs=2e-6)
    value.backward()
    assert source.grad is None and torch.isfinite(result.grad).all()
    assert all(row.abs().sum() > 0 for row in result.grad[:2])
    assert result.grad[2].count_nonzero() == 0
    assert eye_mouth_loss(result, result, organs, mask).item() == 0


def test_eye_mouth_ignores_missing_regions_and_rejects_broadcast_shapes():
    original = torch.zeros(2, 3, 256, 256)
    result = torch.ones_like(original, requires_grad=True)
    organs = torch.ones_like(original)
    mask = torch.zeros_like(original[:, :1])
    value = eye_mouth_loss(result, original, organs, mask)
    value.backward()
    assert value.item() == 0 and result.grad.count_nonzero() == 0
    with pytest.raises(ValueError, match="256px"):
        eye_mouth_loss(result, original, organs[:1], mask)
    with pytest.raises(ValueError, match="256px"):
        eye_mouth_loss(result, original, organs, mask[:, 0])
