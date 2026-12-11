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


def test_native_condition_uses_only_proxy_identity_and_source_motion(monkeypatch):
    from types import SimpleNamespace

    import torch

    from facial_recog.models.anonymizer import geoanon
    from facial_recog.preprocessing.face_geometry import EYE_CONTOURS, MOUTH_CONTOURS

    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)
    identity = np.eye(3, dtype=np.float64)[:2]
    source_coeff = torch.arange(261).float()[None]
    rgb = np.full((512, 512, 3), 100, np.uint8)
    encoder = SimpleNamespace(fit=lambda *_: (identity, identity, rgb, None, source_coeff))

    def parser(_):
        return [torch.zeros((1, 19, 32, 32))]

    inner = np.zeros((256, 256), np.uint8)
    inner[64:192, 64:192] = 255
    lm = np.zeros((478, 3), np.float32)
    for i, line in enumerate(
        (sum(EYE_CONTOURS[:2], ()), sum(EYE_CONTOURS[2:], ()), sum(MOUTH_CONTOURS, ()))
    ):
        ids = list(dict.fromkeys(line))
        angle = np.linspace(0, 2 * np.pi, len(ids), endpoint=False)
        lm[ids, 0] = 210 + 20 * i + 10 * np.cos(angle)
        lm[ids, 1] = 200 + 30 * i + 10 * np.sin(angle)
    geometry = SimpleNamespace(
        source_size=np.array([512, 512]),
        canvas_size=np.array([256, 256]),
        landmarks=lm,
        inner_face_mask=inner,
    )
    cached = geoanon.prepare_target(encoder, parser, rgb, geometry)
    assert not np.any(cached["coeff"][:, :80]) and not np.any(cached["coeff"][:, 144:224])
    for span in (slice(80, 144), slice(224, 227), slice(254, 261)):
        np.testing.assert_array_equal(cached["coeff"][:, span], source_coeff[:, span])

    backend = GeoAnon.__new__(GeoAnon)
    backend.empty = torch.full((1, 77, 768), -2, dtype=torch.float16)
    backend.config = dict(steps=25, guidance_scale=5.0, dilation_px=8, feather_px=8)
    proxy = dict(
        shape=np.ones((1, 80), np.float32),
        identity=np.full((1, 77, 768), 3, np.float16),
        appearance=np.full((1, 77, 768), 4, np.float16),
    )
    captured = []

    def native_landmarks(coeff):
        np.testing.assert_array_equal(coeff[:, :80], proxy["shape"])
        return torch.zeros((1, 68, 2))

    def draw(landmarks, gaze, transform, size):
        np.testing.assert_array_equal(gaze, source_coeff[:, 257:])
        return [Image.new("RGB", (size, size), color=(10, 20, 30))]

    def diffusion(**kwargs):
        captured.append(kwargs)
        return SimpleNamespace(images=[Image.new("RGB", (512, 512))])

    backend.bfm = SimpleNamespace(
        get_lm68=native_landmarks,
        get_vertex=lambda _: torch.tensor([[[132.0, 124.0], [200.0, 124.0], [200.0, 30.0]]]),
    )
    backend.draw = draw
    backend.pipe = diffusion
    for mode in ("null", "donor"):
        backend.render(rgb, np.zeros((256, 256, 3), np.uint8), geometry, cached, proxy, mode, 42)
        rgb[190:270, 190:270] = 255
    assert len(captured) == 2
    for call in captured:
        assert "latents" not in call
        assert call["generator"].initial_seed() == 42
        np.testing.assert_array_equal(call["prompt_embeds"], proxy["identity"])
        assert call["negative_prompt_embeds"] is backend.empty
        assert call["controlnet_negative_prompt_embeds"] is backend.empty
    assert captured[0]["controlnet_prompt_embeds"] is backend.empty
    np.testing.assert_array_equal(captured[1]["controlnet_prompt_embeds"], proxy["appearance"])
    torch.testing.assert_close(captured[0]["image"], captured[1]["image"])


def test_generation_failure_retains_input_and_proxy(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from facial_recog.cli import generate_geoanon as command
    from facial_recog.datasets.manifest import ImageRecord

    cfg_path = Path("configs/anonymizer/geoanon_v1.yaml")
    config = load_runtime_config(cfg_path, "geoanon")
    config.update(proxy_bank=str(tmp_path), geometry_cache=str(tmp_path / "d3dfr"))
    (tmp_path / "manifest.json").write_text("{}")
    split = tmp_path / "splits.csv"
    split.touch()
    records = [
        ImageRecord(path=f"{i}.jpg", split="val", label=i, class_name=f"id{i}") for i in range(2)
    ]
    monkeypatch.setattr(command, "load_runtime_config", lambda *_: {"pins": {"manifest": split}})
    monkeypatch.setattr(command, "_eligible_records", lambda *_: (records, 0))
    monkeypatch.setattr(
        command, "asset_version", lambda *a, **k: dict(lock="test", face_adapter="test")
    )
    monkeypatch.setattr(command, "load_bank", lambda *_: [(dict(proxy="proxy_000", seed=42), {})])
    monkeypatch.setattr(command.ANONYMIZERS, "build", lambda *a, **k: None)
    for op in ("reset_peak_memory_stats", "synchronize", "max_memory_allocated"):
        monkeypatch.setattr(command.torch.cuda, op, lambda: 0)

    def missing(*args):
        raise FileNotFoundError("missing target cache")

    monkeypatch.setattr(command, "sample_inputs", missing)
    args = SimpleNamespace(
        action="generate",
        selection=None,
        config=cfg_path,
        mode="null",
        output=tmp_path / "outputs",
        reuse=None,
    )
    with pytest.raises(RuntimeError, match="2/2 attempts failed"):
        command.run(args, config)
    folder = args.output / "geoanon_null"
    m = json.loads((folder / "manifest.json").read_text())
    assert m["selected_count"] == m["failed"] == len(records)
    assert m["failure_rate"] == 1
    for i, item in enumerate(m["items"]):
        assert item["input"] == records[i].path and item["seed"] == 42 + i
        assert item["proxy"] == "proxy_000" and item["proxy_seed"] == 42
        assert item["status"] == "failed" and "missing target cache" in item["reason"]
        assert item["latency_ms"] >= 0
    assert not list(folder.rglob("*.png"))
