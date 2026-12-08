import numpy as np
import pytest
import torch

from facial_recog.datasets.anonymizer import affine_theta_from_five_points
from facial_recog.datasets.transforms import CANONICAL_FIVE_POINTS_112
from facial_recog.models.anonymizer.cgan import (
    ConditionalUNetGenerator,
    compose_inner_face,
    select_proxy_embeddings,
    spherical_interpolate,
)
from facial_recog.trainers.cgan import (
    ConditionalGANTrainer,
    ada_real_signs,
    masked_reconstruction_per_sample,
)


def test_slerp_preserves_unit_endpoints() -> None:
    start = torch.nn.functional.normalize(torch.randn(4, 16), dim=1)
    end = torch.nn.functional.normalize(torch.randn(4, 16), dim=1)
    torch.testing.assert_close(
        spherical_interpolate(start, end, torch.zeros(4)),
        start,
    )
    torch.testing.assert_close(
        spherical_interpolate(start, end, torch.ones(4)),
        end,
    )
    midpoint = spherical_interpolate(start, end, torch.full((4,), 0.5))
    torch.testing.assert_close(midpoint.norm(dim=1), torch.ones(4))


def test_proxy_selection_obeys_empirical_similarity_threshold() -> None:
    original = torch.tensor([[1.0, 0.0]])
    prototypes = torch.tensor([[0.9, 0.1], [0.0, 1.0], [-1.0, 0.0]])
    selected = select_proxy_embeddings(
        original,
        prototypes,
        maximum_similarity=0.1,
        random=False,
    )
    assert float((original * selected).sum()) <= 0.1


def test_generator_and_composite_keep_background_exact() -> None:
    generator = ConditionalUNetGenerator(
        embedding_dim=16,
        condition_dim=8,
        base_channels=4,
    )
    original = torch.rand(2, 3, 64, 64)
    mask = torch.zeros(2, 1, 64, 64)
    mask[:, :, 16:48, 16:48] = 1
    contour = torch.zeros_like(mask)
    contour[:, :, 24:40, 24:40] = 1
    condition = torch.nn.functional.normalize(torch.randn(2, 16), dim=1)
    prediction = generator(original * (1 - mask), mask, contour, condition)
    assert prediction.shape == original.shape
    final = compose_inner_face(prediction, original, mask, align_color=True)
    torch.testing.assert_close(final * (1 - mask), original * (1 - mask))
    final.mean().backward()
    assert any(parameter.grad is not None for parameter in generator.parameters())


def test_auxiliary_affine_is_identity_for_equally_scaled_canonical_points() -> None:
    points = CANONICAL_FIVE_POINTS_112 * (256.0 / 112.0)
    theta = affine_theta_from_five_points(points, (256, 256), 160)
    half_pixel_offset = -(256.0 / 160.0 - 1.0) / 256.0
    expected = np.asarray(
        [[1.0, 0.0, half_pixel_offset], [0.0, 1.0, half_pixel_offset]],
        dtype=np.float32,
    )
    np.testing.assert_allclose(theta, expected, atol=1e-5)


def test_masked_reconstruction_is_invariant_to_unmasked_canvas_area() -> None:
    target = torch.zeros(2, 3, 8, 8)
    prediction = target.clone()
    mask = torch.zeros(2, 1, 8, 8)
    mask[0, :, 2:6, 2:6] = 1.0
    mask[1, :, 3:5, 3:5] = 1.0
    prediction[0, :, 2:6, 2:6] = 0.25
    prediction[1, :, 3:5, 3:5] = 0.25
    loss = masked_reconstruction_per_sample(prediction, target, mask)
    torch.testing.assert_close(loss, torch.full((2,), 0.25))


def test_masked_reconstruction_rejects_invalid_mask_shape() -> None:
    image = torch.zeros(1, 3, 8, 8)
    with pytest.raises(ValueError, match="Nx1xHxW"):
        masked_reconstruction_per_sample(image, image, torch.zeros(1, 3, 8, 8))


def _ada_trainer() -> ConditionalGANTrainer:
    trainer = object.__new__(ConditionalGANTrainer)
    trainer.ada_interval = 2
    trainer.global_step = 0
    trainer.ada_target = 0.6
    trainer.ada_speed_kimg = 1.0
    trainer.ada_probability = 0.4
    trainer.ada_maximum_probability = 1.0
    trainer.ada_sign_sum = torch.zeros(())
    trainer.ada_sign_count = 0
    trainer.ada_last_statistic = None
    return trainer


def test_ada_real_signs_use_image_level_patchgan_scores() -> None:
    logits = torch.tensor(
        [
            [[[100.0, -1.0], [-1.0, -1.0]]],
            [[[20.0, -2.0], [-2.0, -2.0]]],
        ]
    )
    torch.testing.assert_close(ada_real_signs(logits), torch.ones(2))


def test_ada_probability_uses_all_images_in_update_interval() -> None:
    trainer = _ada_trainer()
    trainer.global_step = 1
    trainer._update_ada(torch.ones(8, 1))
    assert trainer.ada_probability == 0.4
    trainer.global_step = 2
    trainer._update_ada(-torch.ones(1, 1))
    assert trainer.ada_last_statistic == pytest.approx(7 / 9)
    assert trainer.ada_probability == pytest.approx(0.409)
    assert trainer.ada_sign_sum.item() == 0.0
    assert trainer.ada_sign_count == 0


def test_ada_probability_does_not_move_at_exact_signed_target() -> None:
    trainer = _ada_trainer()
    trainer.ada_interval = 1
    trainer.global_step = 1
    trainer._update_ada(torch.tensor([[1.0], [1.0], [1.0], [1.0], [-1.0]]))
    assert trainer.ada_last_statistic == pytest.approx(0.6)
    assert trainer.ada_probability == 0.4


def test_ada_probability_respects_configured_maximum() -> None:
    trainer = _ada_trainer()
    trainer.ada_interval = 1
    trainer.global_step = 1
    trainer.ada_speed_kimg = 0.001
    trainer.ada_maximum_probability = 0.5
    trainer._update_ada(torch.ones(4, 1))
    assert trainer.ada_probability == 0.5


def test_cgan_resume_rejects_legacy_ada_statistic(tmp_path) -> None:
    checkpoint = tmp_path / "legacy.pt"
    torch.save({"ada_statistic_definition": "legacy_positive_rate"}, checkpoint)
    trainer = object.__new__(ConditionalGANTrainer)
    trainer.device = torch.device("cpu")
    with pytest.raises(ValueError, match="legacy ADA positive-rate"):
        trainer.resume(checkpoint)
