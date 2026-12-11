from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from facial_recog.cli.generate_baseline import _configured_runs, _run_name, generate
from facial_recog.core.config import load_runtime_config
from facial_recog.datasets.manifest import ImageRecord, write_manifest
from facial_recog.models.anonymizer.baselines import GaussianAnonymizer
from facial_recog.preprocessing.face_geometry import FaceGeometry, save_geometry


def _image(width: int = 20, height: int = 16) -> np.ndarray:
    y, x = np.mgrid[:height, :width]
    return np.stack((x * 11, y * 13, (x + y) * 7), axis=2).astype(np.uint8)


def _save_geometry(
    path: Path,
    mask: np.ndarray,
    *,
    source_size: tuple[int, int] | None = None,
) -> None:
    height, width = mask.shape
    source_width, source_height = source_size or (width, height)
    save_geometry(
        FaceGeometry(
            landmarks=np.zeros((478, 3), dtype=np.float32),
            five_points=np.zeros((5, 2), dtype=np.float32),
            face_box=np.asarray([0, 0, source_width, source_height], dtype=np.int32),
            expression_contour=np.zeros_like(mask),
            inner_face_mask=mask,
            source_size=np.asarray([source_width, source_height], dtype=np.int32),
            canvas_size=np.asarray([width, height], dtype=np.int32),
        ),
        path,
    )


def test_gaussian_changes_only_the_supplied_inner_face_mask() -> None:
    image = _image()
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    mask[3:13, 5:16] = 255
    result = np.asarray(GaussianAnonymizer().anonymize(image, strength=3, face_mask=mask))
    np.testing.assert_array_equal(result[mask == 0], image[mask == 0])
    assert np.any(result[mask == 255] != image[mask == 255])
    with pytest.raises(ValueError, match="inner-face mask is required"):
        GaussianAnonymizer().anonymize(image, strength=3)


def test_generation_uses_test_manifest_and_cached_mask(tmp_path: Path) -> None:
    input_root = tmp_path / "images"
    output_root = tmp_path / "output"
    geometry_root = tmp_path / "geometry"
    records = [
        ImageRecord("person/a.jpg", "test", 0, "person"),
        ImageRecord("person/b.jpg", "test", 0, "person"),
        ImageRecord("person/train.jpg", "train", 0, "person"),
    ]
    manifest_path = tmp_path / "splits.csv"
    write_manifest(manifest_path, records)
    for record in records:
        path = input_root / record.path
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(_image(), mode="RGB").save(path)
    mask = np.zeros((24, 32), dtype=np.uint8)
    mask[4:20, 8:26] = 255
    _save_geometry(
        geometry_root / "person/a.npz",
        mask,
        source_size=(20, 16),
    )

    manifest = generate(
        input_root,
        output_root,
        method="gaussian",
        strength=3,
        manifest_path=manifest_path,
        geometry_root=geometry_root,
        split="test",
        missing_geometry="skip",
        canvas_size=(32, 24),
    )

    assert manifest["selected_count"] == 2
    assert manifest["count"] == 1
    assert manifest["skipped_missing_geometry"] == 1
    assert manifest["feather_radius"] == 5.0
    assert manifest["png_compress_level"] == 3
    assert manifest["coordinate_space"] == "geometry_canvas"
    assert manifest["canvas_size"] == [32, 24]
    assert (output_root / "person/a.png").is_file()
    assert not (output_root / "person/b.png").exists()
    assert not (output_root / "person/train.png").exists()
    generated = next(item for item in manifest["items"] if item["status"] == "ok")
    assert generated["mask_source"] == "cached_inner_face_mask"
    with Image.open(output_root / "person/a.png") as image:
        assert image.size == (32, 24)


def test_baseline_config_expands_all_declared_strengths() -> None:
    root = Path(__file__).resolve().parents[1]
    config = load_runtime_config(root / "configs/anonymizer/baselines.yaml", "baseline")
    runs = _configured_runs(config, None, None)
    assert runs == [
        ("gaussian", 5.0),
        ("gaussian", 11.0),
        ("gaussian", 21.0),
        ("gaussian", 31.0),
        ("mosaic", 8.0),
        ("mosaic", 16.0),
        ("mosaic", 24.0),
        ("mosaic", 32.0),
    ]
    assert _run_name("gaussian", 11) == "gaussian_sigma11"
    assert _run_name("mosaic", 16) == "mosaic_block16"

def test_independent_backend_is_excluded_from_signal_baselines(monkeypatch):
    import sys

    from facial_recog.cli.generate_baseline import parse_args

    monkeypatch.setattr(sys, "argv", ["fr-generate-baseline", "--method", "geoanon"])
    with pytest.raises(SystemExit) as error:
        parse_args()
    assert error.value.code == 2
