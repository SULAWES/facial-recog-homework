from pathlib import Path

import numpy as np

from facial_recog.datasets.manifest import ImageRecord, write_manifest
from facial_recog.datasets.torch_datasets import FaceIdentityDataset
from facial_recog.preprocessing.face_geometry import FaceGeometry, save_geometry


def _geometry(path: Path) -> None:
    save_geometry(
        FaceGeometry(
            landmarks=np.zeros((478, 3), dtype=np.float32),
            five_points=np.zeros((5, 2), dtype=np.float32),
            face_box=np.asarray([0, 0, 1, 1], dtype=np.int32),
            expression_contour=np.zeros((256, 256), dtype=np.uint8),
            inner_face_mask=np.zeros((256, 256), dtype=np.uint8),
            source_size=np.asarray([16, 16], dtype=np.int32),
            canvas_size=np.asarray([256, 256], dtype=np.int32),
        ),
        path,
    )


def test_missing_geometry_is_filtered_before_training(tmp_path: Path) -> None:
    manifest = tmp_path / "splits.csv"
    write_manifest(
        manifest,
        [
            ImageRecord("a/one.png", "train", 0, "a"),
            ImageRecord("b/two.png", "train", 1, "b"),
        ],
    )
    geometry_root = tmp_path / "geometry"
    _geometry(geometry_root / "a/one.npz")
    dataset = FaceIdentityDataset(
        tmp_path / "images",
        manifest,
        "train",
        geometry_root=geometry_root,
        missing_geometry="skip",
    )
    assert len(dataset) == 1
    assert dataset.missing_geometry_count == 1
    assert dataset.records[0].path == "a/one.png"
