import copy
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml
from PIL import Image

from facial_recog.core.config import load_runtime_config
from facial_recog.core.registry import ANONYMIZERS
from facial_recog.datasets.generation_manifest import successful_paths
from facial_recog.models.anonymizer import GeoAnon
from facial_recog.models.anonymizer.geoanon_geometry import (
    affine_chain,
    composite,
    replacement_masks,
)


@pytest.mark.parametrize(
    "patch",
    [
        {"unknown": 1},
        {"proxy_count": 31},
        {"seed": True},
        {"steps": 0},
        {"guidance_scale": float("nan")},
        {"backend": "controlnet"},
        {"geometry_cache": ""},
    ],
)
def test_geoanon_strict_config(tmp_path, patch):
    spec = load_runtime_config("configs/anonymizer/geoanon_v1.yaml", "geoanon")
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump({**spec, **patch}))
    with pytest.raises(ValueError):
        load_runtime_config(path, "geoanon")
    assert "geoanon" in ANONYMIZERS.names()
    assert GeoAnon.__name__ == "GeoAnon"


def test_union_occlusion_and_inverse_composition():
    inner = np.zeros((512, 512), np.uint8)
    projected, occlusion, protected = (inner.copy() for _ in range(3))
    inner[150:230, 140:210] = 255
    projected[180:260, 170:250] = 1
    occlusion[160:170, 145:200] = 17
    protected[165:172, 160:180] = 1
    core, alpha = replacement_masks(inner, projected, occlusion, protected, 8, 8)
    assert core[162, 155] and alpha[162, 155] == 0
    assert alpha[167, 164] == 1 and alpha[247, 240] == 1
    assert np.any((alpha > 0) & (alpha < 1))
    crop = np.array([[2.0, 0.0, 20.0], [0.0, 2.0, -10.0]])
    inverse = cv2.invertAffineTransform(crop)
    np.testing.assert_allclose(affine_chain(crop, inverse), np.eye(3)[:2])
    rgb = np.full((256, 256, 3), 245, np.uint8)
    final = composite(rgb, np.zeros((512, 512, 3), np.uint8), alpha, inverse)
    assert final[110, 82].max() == 0 and (final[15, 40] == 245).all()


def test_geoanon_manifest_requires_final_png_and_full_accounting(tmp_path):
    path = tmp_path / "face.png"
    Image.new("RGB", (256, 256)).save(path)
    row = dict(
        input="face.jpg",
        output="face.png",
        full_index=8,
        seed=50,
        proxy="proxy_000",
        proxy_seed=42,
        mask_source="geoanon_projected_union",
        status="ok",
        png_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    m = dict(
        method="geoanon",
        seed=42,
        count=1,
        failed=0,
        selected_count=1,
        strength=1,
        action="generate",
        appearance_mode="null",
        items=[row],
    )
    assert successful_paths(m, tmp_path) == {"face.jpg"}
    for changed in (
        dict(count=2),
        dict(failed=1),
        dict(items=[row, row]),
        dict(items=[{**row, "mask_source": "cached_inner_face_mask"}]),
        dict(items=[{**row, "status": "failed"}]),
        dict(items=[{**row, "seed": 42}]),
    ):
        with pytest.raises(ValueError):
            successful_paths({**m, **changed}, tmp_path)
    extra = tmp_path / "unexpected.png"
    extra.write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="inventory"):
        successful_paths(m, tmp_path)
    extra.unlink()
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        successful_paths(m, tmp_path)
    old = copy.deepcopy(m)
    old["method"] = "controlnet"
    assert not successful_paths(old, Path(tmp_path))
