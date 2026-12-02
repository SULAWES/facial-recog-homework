from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from facial_recog.cli.eval_joint import JointImageDataset
from facial_recog.datasets.manifest import ImageRecord
from facial_recog.evaluation.joint import pareto_frontier_flags
from facial_recog.preprocessing.face_geometry import (
    FaceGeometry,
    save_geometry,
    source_image_to_canvas,
)


def test_pareto_frontier_minimizes_identity_accuracy_and_maximizes_ecr() -> None:
    rows = [
        {"identity_top1": 0.8, "ecr": 0.9},
        {"identity_top1": 0.5, "ecr": 0.8},
        {"identity_top1": 0.6, "ecr": 0.7},
        {"identity_top1": 0.3, "ecr": 0.6},
    ]
    assert pareto_frontier_flags(rows) == [True, True, False, True]


def _joint_fixture(tmp_path: Path) -> tuple[list[ImageRecord], Path, Path, Path]:
    original_root = tmp_path / "original"
    anonymous_root = tmp_path / "anonymous"
    geometry_root = tmp_path / "geometry"
    relative = Path("person/a.png")
    y, x = np.mgrid[:16, :20]
    source = np.stack((x * 11, y * 13, (x + y) * 7), axis=2).astype(np.uint8)
    (original_root / relative).parent.mkdir(parents=True)
    Image.fromarray(source, mode="RGB").save(original_root / relative)
    geometry = FaceGeometry(
        landmarks=np.zeros((478, 3), dtype=np.float32),
        five_points=np.asarray(
            [[6, 6], [14, 6], [10, 9], [7, 13], [13, 13]],
            dtype=np.float32,
        ),
        face_box=np.asarray([3, 3, 17, 15], dtype=np.int32),
        expression_contour=np.zeros((24, 32), dtype=np.uint8),
        inner_face_mask=np.full((24, 32), 255, dtype=np.uint8),
        source_size=np.asarray([20, 16], dtype=np.int32),
        canvas_size=np.asarray([32, 24], dtype=np.int32),
    )
    save_geometry(geometry, geometry_root / relative.with_suffix(".npz"))
    (anonymous_root / relative).parent.mkdir(parents=True)
    Image.fromarray(source_image_to_canvas(source, geometry), mode="RGB").save(
        anonymous_root / relative
    )
    return (
        [ImageRecord(relative.as_posix(), "test", 0, "person")],
        original_root,
        anonymous_root,
        geometry_root,
    )


def _joint_dataset(
    records: list[ImageRecord],
    image_root: Path,
    geometry_root: Path,
    *,
    anonymized: bool,
) -> JointImageDataset:
    return JointImageDataset(
        records,
        image_root,
        geometry_root,
        anonymized=anonymized,
        identity_size=112,
        expression_size=48,
        canvas_size=(32, 24),
        identity_normalization="arcface",
        clahe_clip_limit=2.0,
        clahe_tile_grid_size=(8, 8),
    )


def test_joint_dataset_canonicalizes_original_and_requires_canvas_anonymous(
    tmp_path: Path,
) -> None:
    records, original_root, anonymous_root, geometry_root = _joint_fixture(tmp_path)
    original_identity, original_expression, _ = _joint_dataset(
        records,
        original_root,
        geometry_root,
        anonymized=False,
    )[0]
    anonymous_identity, anonymous_expression, _ = _joint_dataset(
        records,
        anonymous_root,
        geometry_root,
        anonymized=True,
    )[0]
    torch.testing.assert_close(original_identity, anonymous_identity)
    torch.testing.assert_close(original_expression, anonymous_expression)

    wrong = np.zeros((16, 20, 3), dtype=np.uint8)
    Image.fromarray(wrong, mode="RGB").save(anonymous_root / records[0].path)
    with pytest.raises(ValueError, match="must use geometry canvas"):
        _joint_dataset(
            records,
            anonymous_root,
            geometry_root,
            anonymized=True,
        )[0]
