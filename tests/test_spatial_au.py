from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from facial_recog.cli.benchmark_anonymizers import _tensor_batch
from facial_recog.core.config import load_runtime_config, load_yaml
from facial_recog.datasets.anonymizer import AnonymizationDataset
from facial_recog.datasets.manifest import ImageRecord, write_manifest
from facial_recog.models.anonymizer.au import AU_ORDER
from facial_recog.models.anonymizer.cgan import AdaptiveInstanceNorm, ConditionalUNetGenerator
from facial_recog.models.anonymizer.protocol import build_cgan_generator, conditioning_contract
from facial_recog.preprocessing.au_regions import au_region_maps
from facial_recog.preprocessing.face_geometry import (
    EXPRESSION_CONTOURS,
    FACE_OVAL,
    geometry_from_landmarks,
    save_geometry,
)

ROOT = Path(__file__).resolve().parents[1]


def test_benchmark_batches_keep_au_alignment_and_spatial_maps():
    records = [
        {"image": torch.full((3, 8, 8), float(i)), "path": str(i),
         "au_quad": torch.ones(4, 2) * i, "au_regions": torch.ones(3, 8, 8) * i}
        for i in range(3)
    ]
    batch = _tensor_batch(records, [2, 0])
    assert set(batch) == {"image", "au_quad", "au_regions"}
    torch.testing.assert_close(batch["au_regions"][0], records[2]["au_regions"])
    torch.testing.assert_close(batch["au_quad"][1], records[0]["au_quad"])


def face_geometry():
    points = np.full((478, 3), 0.5, np.float32)
    angles = np.linspace(-np.pi / 2, 3 * np.pi / 2, len(FACE_OVAL), endpoint=False)
    points[list(FACE_OVAL), :2] = np.stack(
        (0.5 + 0.42 * np.cos(angles), 0.5 + 0.46 * np.sin(angles)), axis=1,
    )
    for i, contour in enumerate(EXPRESSION_CONTOURS):
        left = i in (0, 1, 4, 5)
        center = (0.32 if left else 0.68, 0.30 if i < 4 else 0.40)
        if i >= 8:
            center = (0.5, 0.72)
        phase = np.linspace(0, 2 * np.pi, len(contour), endpoint=False)
        points[list(contour), :2] = np.stack(
            (center[0] + 0.09 * np.cos(phase), center[1] + 0.035 * np.sin(phase)), axis=1,
        )
    return geometry_from_landmarks(points, (320, 180), canvas_size=(256, 256))


def test_region_geometry_support_coordinates_and_overlap():
    geometry = face_geometry()
    regions = au_region_maps(geometry)
    assert regions.shape == (3, 256, 256) and np.isfinite(regions).all()
    assert regions.min() >= 0 and regions.sum(axis=0).max() <= 1.000001
    assert not regions[:, geometry.inner_face_mask == 0].any()
    rows = np.arange(256)[None, :, None]
    centroids = (regions * rows).sum((1, 2)) / regions.sum((1, 2))
    assert centroids[0] < centroids[1] < centroids[2]
    # Represent the same cached geometry in a different source resolution.
    transformed = replace(
        geometry, landmarks=geometry.landmarks * np.array([2, 3, 1]),
        five_points=geometry.five_points * np.array([2, 3]),
        source_size=np.array([640, 540]),
    )
    np.testing.assert_allclose(au_region_maps(transformed), regions, atol=1e-6)
    with pytest.raises(ValueError, match="eye centers"):
        au_region_maps(replace(geometry, five_points=np.zeros_like(geometry.five_points)))
    with pytest.raises(ValueError, match="nonempty"):
        au_region_maps(replace(geometry, inner_face_mask=np.zeros_like(geometry.inner_face_mask)))


def test_feature_outside_existing_edit_mask_stays_zero_without_fallback():
    geometry = face_geometry()
    mask = geometry.inner_face_mask.copy()
    mask[128:] = 0
    regions = au_region_maps(replace(geometry, inner_face_mask=mask))
    assert regions[0].sum() > 0 and regions[2].sum() == 0
    assert not regions[:, mask == 0].any()


@pytest.mark.parametrize("no_intersection", [False, True])
def test_dataset_flips_au_regions_with_canvas(tmp_path, no_intersection):
    geometry = face_geometry()
    if no_intersection:
        mask = geometry.inner_face_mask.copy()
        mask[au_region_maps(geometry).sum(axis=0) > 0] = 0
        assert mask.any()
        geometry = replace(geometry, inner_face_mask=mask)
    save_geometry(geometry, tmp_path / "geometry/sample.npz")
    Image.new("RGB", (320, 180), (20, 80, 140)).save(tmp_path / "sample.png")
    write_manifest(tmp_path / "splits.csv", [ImageRecord("sample.png", "train", -1, "x")])
    kwargs = dict(
        root=tmp_path, manifest=tmp_path / "splits.csv", split="train",
        geometry_root=tmp_path / "geometry", include_au_geometry=True, include_au_regions=True,
    )
    plain = AnonymizationDataset(**kwargs)[0]
    if no_intersection:
        assert plain["mask"].any() and not plain["au_regions"].any()
        assert plain["au_regions"].shape == (3, 256, 256)
    flipped = AnonymizationDataset(
        **kwargs, augment=True, horizontal_flip_probability=1.0,
    )[0]
    torch.testing.assert_close(flipped["au_regions"], plain["au_regions"].flip(-1), rtol=0, atol=0)
    torch.testing.assert_close(flipped["mask"], plain["mask"].flip(-1), rtol=0, atol=0)


def test_regional_modulation_localizes_direct_effect_and_backpropagates():
    torch.manual_seed(9)
    layer = AdaptiveInstanceNorm(4, 8, expression=True, spatial_expression=True)
    with torch.no_grad():
        layer.expression_style.weight.normal_(std=0.1)
        layer.style.weight.normal_(std=0.1)
    x = torch.randn(2, 4, 16, 16, requires_grad=True)
    identity = torch.randn(2, 8, requires_grad=True)
    au = torch.randn(2, 3, 8, requires_grad=True)
    maps = torch.zeros(2, 3, 16, 16)
    maps[:, 0, :4] = 1
    maps[:, 1, 5:9] = 1
    maps[:, 2, 11:15] = 1
    before = layer(x, identity, au, maps)
    changed = au.detach().clone()
    changed[:, 2] += 2
    after = layer(x, identity, changed, maps)
    torch.testing.assert_close(before[:, :, :11], after[:, :, :11], rtol=0, atol=0)
    assert not torch.equal(before[:, :, 11:15], after[:, :, 11:15])
    before.square().mean().backward()
    assert all(torch.isfinite(t.grad).all() and t.grad.abs().sum() > 0 for t in (x, identity, au))
    # With no AU support, direct modulation is exactly identity-only everywhere.
    empty = torch.zeros_like(maps)
    torch.testing.assert_close(
        layer(x, identity, au, empty), layer(x, identity, changed, empty), rtol=0, atol=0,
    )


def test_region_routing_isolates_au_groups_and_decoder_inputs():
    g = ConditionalUNetGenerator(
        embedding_dim=3, condition_dim=8, base_channels=4, au_dim=12, spatial_au=True,
    )
    assert g.bottleneck_style.expression_style is None
    assert all(getattr(g, f"up{i}").adain.spatial_expression for i in range(1, 6))
    groups = ((1, 2, 4, 5, 6), (6, 9), (12, 15, 17, 20, 25, 26))
    for index, au in enumerate(AU_ORDER):
        expected = [int(au in group) for group in groups]
        assert g.au_region_routing[:, index].tolist() == expected
    raw = torch.randn(2, 12, requires_grad=True)
    encoded = g.expression_condition(raw[:, None] * g.au_region_routing[None])
    gradient = torch.autograd.grad(encoded[:, 2].sum(), raw)[0]
    assert torch.count_nonzero(gradient[:, :6]) == 0
    assert gradient[:, 6:].abs().sum() > 0
    rgb, mask = torch.rand(2, 3, 64, 64), torch.ones(2, 1, 64, 64)
    with pytest.raises(ValueError, match="canvas-aligned AU regions"):
        g(rgb, mask, mask, torch.rand(2, 3), raw)
    with torch.no_grad():
        for module in g.modules():
            if isinstance(module, AdaptiveInstanceNorm) and module.expression_style is not None:
                module.expression_style.weight.normal_(std=0.1)
    regions = torch.rand(2, 3, 64, 64) / 3
    output = g(rgb, mask, mask, torch.rand(2, 3), raw, regions)
    assert output.shape == rgb.shape and torch.isfinite(output).all()
    output.square().mean().backward()
    assert raw.grad.abs().sum() > 0
    assert g.expression_condition[0].weight.grad.abs().sum() > 0


def test_spatial_generator_parameter_budget_and_legacy_contract():
    base = load_runtime_config(ROOT / "configs/anonymizer/cgan_alpha_v6_contour_decay.yaml", "cgan")
    settings = deepcopy(base)
    settings["model"]["generator"] = "conditional_unet_adain_au_spatial"
    old, new = build_cgan_generator(base), build_cgan_generator(settings)
    old_count = sum(p.numel() for p in old.parameters())
    new_count = sum(p.numel() for p in new.parameters())
    assert old_count == 4568003 and 0.97 * old_count < new_count <= old_count
    kwargs = dict(expression_weight=12.0, expression_decay={"minimum_weight": 3.0, "power": 2.0})
    original = conditioning_contract(12, "alpha_decay", None, **kwargs)
    spatial = conditioning_contract(12, "alpha_decay", None, **kwargs, spatial_au=True)
    assert original["version"] == 2 and original["modulation"] == "independent_additive_adain"
    assert spatial["version"] == 3 and spatial["expression_loss"] == original["expression_loss"]
    assert spatial["spatial_au"]["injection"] == "five_decoder_layers_only"


@pytest.mark.parametrize("missing", ["aux_au", "evaluation"])
def test_spatial_config_requires_teacher_and_shared_validation(tmp_path, missing):
    import yaml

    config = load_yaml(ROOT / "configs/anonymizer/cgan_alpha_v6_contour_decay.yaml")
    config["model"]["generator"] = "conditional_unet_adain_au_spatial"
    del config[missing]
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="requires aux_au and evaluation"):
        load_runtime_config(path, "cgan")

def test_native_organ_condition_tracks_landmarks_and_flip(tmp_path):
    geometry = face_geometry()
    geometry.expression_contour.fill(0)
    save_geometry(geometry, tmp_path / "geometry/sample.npz")
    Image.new("RGB", (320, 180)).save(tmp_path / "sample.png")
    write_manifest(tmp_path / "splits.csv", [ImageRecord("sample.png", "train", -1, "x")])
    options = dict(root=tmp_path, manifest=tmp_path / "splits.csv", split="train",
                   geometry_root=tmp_path / "geometry", contour_dilation=0,
                   organ_condition_size=(512, 512))
    sample = AnonymizationDataset(**options)[0]
    contour = sample["contour"]
    assert contour.shape == (3, 512, 512) and sample["image"].shape == (3, 256, 256)
    for channel, center in zip(contour, (.30, .40, .72), strict=True):
        y, _ = channel.nonzero(as_tuple=True)
        assert abs(y.float().mean() / 512 - center) < .02
        assert ((channel > 0) & (channel < 1)).any()
    flipped = AnonymizationDataset(**options, augment=True, horizontal_flip_probability=1)[0]
    torch.testing.assert_close(flipped["contour"], contour.flip(-1))
