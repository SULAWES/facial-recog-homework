import copy

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from facial_recog.models.anonymizer.cgan import (
    AdaptiveInstanceNorm,
    ConditionalUNetGenerator,
    expression_gradient_loss,
    select_path_proxy_embeddings,
    spherical_interpolate,
)
from facial_recog.models.anonymizer.protocol import (
    EVALUATION_PROTOCOL,
    conditioning_contract,
)
from facial_recog.trainers.cgan import ConditionalGANTrainer


class Identity(nn.Module):
    def forward(self, image, theta):
        return F.normalize(image.mean((2, 3)), dim=1)


class AU(nn.Module):
    metadata = {"test_teacher": True}

    def forward(self, image, quad):
        return image.mean((2, 3)).repeat(1, 4) - 0.1


def trainer_for_test(tmp_path):
    g = ConditionalUNetGenerator(embedding_dim=3, condition_dim=8, base_channels=4, au_dim=12)
    d = nn.Conv2d(3, 1, 1)
    go, do = torch.optim.Adam(g.parameters()), torch.optim.Adam(d.parameters())
    return ConditionalGANTrainer(
        g,
        d,
        Identity(),
        F.normalize(torch.randn(16, 3), dim=1),
        proxy_maximum_similarity=0.1,
        push_margin=0.35,
        generator_optimizer=go,
        discriminator_optimizer=do,
        generator_scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(go, 2),
        discriminator_scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(do, 2),
        device=torch.device("cpu"),
        checkpoint_dir=tmp_path,
        amp_dtype=torch.bfloat16,
        alpha_zero_probability=0.2,
        alpha_one_probability=0.3,
        adversarial_weight=1.0,
        identity_weight=8.0,
        expression_weight=12.0,
        reconstruction_weight=20.0,
        push_weight=4.0,
        align_color=False,
        gradient_clip_norm=5.0,
        ada_initial_probability=0.0,
        ada_maximum_probability=1.0,
        ada_target=0.6,
        ada_interval=4,
        ada_speed_kimg=500.0,
        ada_brightness=0.1,
        ada_contrast=0.2,
        au_teacher=AU(),
        au_weight=8.0,
        expression_scope="alpha_zero",
        evaluation={"protocol": EVALUATION_PROTOCOL, "proxy_seed": 42, "alphas": [0.0, 0.5, 1.0]},
    )


def samples(count=3):
    return [
        dict(
            image=torch.rand(3, 64, 64),
            mask=torch.ones(1, 64, 64),
            soft_mask=torch.ones(1, 64, 64),
            contour=torch.ones(1, 64, 64),
            aux_theta=torch.zeros(2, 3),
            au_quad=torch.zeros(4, 2),
            path=f"{i}.jpg",
        )
        for i in range(count)
    ]


def test_au_and_identity_have_independent_effects_and_gradients():
    torch.manual_seed(12)
    g = ConditionalUNetGenerator(embedding_dim=3, condition_dim=8, base_channels=4, au_dim=12)
    # Neutral affine initialization initially masks both condition encoders;
    # use nonzero learned-affine stand-ins to test both paths independently.
    with torch.no_grad():
        for module in g.modules():
            if isinstance(module, AdaptiveInstanceNorm):
                module.style.weight.normal_(std=0.05)
                module.expression_style.weight.normal_(std=0.05)
    rgb, mask = torch.rand(2, 3, 64, 64), torch.ones(2, 1, 64, 64)
    identity, au = torch.randn(2, 3, requires_grad=True), torch.randn(2, 12, requires_grad=True)
    output = g(rgb, mask, mask, identity, au)
    assert not torch.equal(output, g(rgb, mask, mask, identity, au + 1))
    assert not torch.equal(output, g(rgb, mask, mask, identity + 1, au))
    output.square().mean().backward()
    assert identity.grad.norm() > 0 and au.grad.norm() > 0
    assert g.expression_condition[0].weight.grad.norm() > 0
    with pytest.raises(ValueError, match="AU condition"):
        g(rgb, mask, mask, identity)
    legacy = ConditionalUNetGenerator(embedding_dim=3, condition_dim=8, base_channels=4)
    assert not any("expression" in key for key in legacy.state_dict())
    with pytest.raises(ValueError, match="Legacy"):
        legacy(rgb, mask, mask, identity, au)


def test_path_proxies_are_order_batch_rng_and_alpha_independent():
    torch.manual_seed(3)
    original = F.normalize(torch.randn(20, 16), dim=1)
    centers = F.normalize(torch.randn(32, 16), dim=1)
    paths = [f"identity/{i}.jpg" for i in range(20)]
    before = torch.random.get_rng_state().clone()
    selected = select_path_proxy_embeddings(original, centers, 0.1, paths, 42)
    assert torch.equal(before, torch.random.get_rng_state())
    assert bool(((original * selected).sum(1) <= 0.1 + 1e-6).all())
    reordered = select_path_proxy_embeddings(original.flip(0), centers, 0.1, paths[::-1], 42)
    torch.testing.assert_close(reordered.flip(0), selected)
    partitioned = torch.cat(
        [
            select_path_proxy_embeddings(original[i : i + 1], centers, 0.1, paths[i : i + 1], 42)
            for i in range(20)
        ]
    )
    torch.testing.assert_close(partitioned, selected)
    assert not torch.equal(
        selected, select_path_proxy_embeddings(original, centers, 0.1, paths, 43)
    )
    fallback = select_path_proxy_embeddings(original, centers, -2.0, paths, 42)
    torch.testing.assert_close(fallback, centers[(original @ centers.T).argmin(1)])


def test_contour_applies_only_to_self_reconstruction_but_au_applies_to_all(tmp_path):
    trainer = trainer_for_test(tmp_path)
    batch = next(iter(DataLoader(samples(), batch_size=3)))
    original = batch["image"]
    final = torch.rand_like(original, requires_grad=True)
    alpha = torch.tensor([0.0, 0.5, 1.0])
    target = trainer._au_target(batch)
    assert not target.requires_grad
    losses = trainer._generator_losses(
        final,
        original,
        batch["soft_mask"],
        batch["contour"],
        batch["aux_theta"],
        F.normalize(torch.rand(3, 3), dim=1),
        F.normalize(torch.rand(3, 3), dim=1),
        alpha,
        augment_adversarial=False,
        au_quad=batch["au_quad"],
        au_target=target,
    )
    torch.testing.assert_close(
        losses["expression"],
        expression_gradient_loss(final[:1], original[:1], batch["contour"][:1]),
    )
    gradient = torch.autograd.grad(losses["expression"], final, retain_graph=True)[0]
    assert gradient[0].norm() > 0 and torch.count_nonzero(gradient[1:]) == 0
    au_gradient = torch.autograd.grad(losses["au"], final)[0]
    assert all(row.norm() > 0 for row in au_gradient)


def test_validation_covers_each_image_at_every_alpha_and_reuses_source_au(tmp_path):
    trainer = trainer_for_test(tmp_path)
    records = samples(3)
    calls = []
    inputs = []
    teacher_hook = trainer.au_teacher.register_forward_hook(
        lambda module, args, out: calls.append(out.requires_grad)
    )
    generator_hook = trainer.generator.register_forward_pre_hook(
        lambda module, args: inputs.append((args[3].clone(), args[4].clone()))
    )
    report = trainer.run_validation(DataLoader(records, batch_size=2))
    teacher_hook.remove()
    generator_hook.remove()
    assert report["source_samples"] == 3 and report["samples"] == 9
    assert set(report["by_alpha"]) == {"0.0", "0.5", "1.0"}
    assert all(v["samples"] == 3 for v in report["by_alpha"].values())
    assert report["by_alpha"]["0.5"]["expression"] == report["by_alpha"]["1.0"]["expression"] == 0
    assert report["by_alpha"]["0.5"]["reconstruction"] == 0
    assert report["total"] == pytest.approx(
        sum(v["total"] for v in report["by_alpha"].values()) / 3
    )
    assert len(calls) == 8 and not any(calls)  # 1 target + 3 predictions per batch
    for batch_index, batch in enumerate(DataLoader(records, batch_size=2)):
        source = trainer.auxiliary_encoder(batch["image"], batch["aux_theta"])
        proxy = select_path_proxy_embeddings(source, trainer.prototypes, 0.1, batch["path"], 42)
        target = trainer._au_target(batch)
        for index, alpha in enumerate([0.0, 0.5, 1.0]):
            identity, au = inputs[batch_index * 3 + index]
            torch.testing.assert_close(
                identity, spherical_interpolate(source, proxy, torch.full((len(source),), alpha))
            )
            torch.testing.assert_close(au, target)
    trainer.save_preview(DataLoader(records, batch_size=2), 1)
    assert (tmp_path / "previews/epoch_001.png").is_file()


@pytest.mark.parametrize("change", ["scope", "seed", "alphas", "legacy"])
def test_resume_rejects_changed_conditioning_contract(tmp_path, change):
    trainer = trainer_for_test(tmp_path)
    state = trainer._checkpoint_state(1, {})
    modified = copy.deepcopy(state)
    if change == "legacy":
        del modified["conditioning_contract"]
    elif change == "scope":
        modified["conditioning_contract"]["expression_scope"] = "all"
    elif change == "seed":
        modified["conditioning_contract"]["evaluation"]["proxy_seed"] = 43
    else:
        modified["conditioning_contract"]["evaluation"]["alphas"] = [0.0, 1.0]
    path = tmp_path / "changed.pt"
    torch.save(modified, path)
    with pytest.raises(ValueError, match="conditioning/evaluation"):
        trainer.resume(path)
    assert trainer.conditioning == conditioning_contract(12, "alpha_zero", trainer.evaluation)
