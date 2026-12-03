import json

import numpy as np
import pytest
from PIL import Image

from facial_recog.cli.benchmark_anonymizers import _summary
from facial_recog.cli.eval_quality import _fid_distance, _validate_run
from facial_recog.datasets.manifest import ImageRecord


def test_quality_run_requires_exact_geometry_canvas_subset(tmp_path) -> None:
    run_root = tmp_path / "run"
    output = run_root / "person" / "image.png"
    output.parent.mkdir(parents=True)
    Image.fromarray(np.zeros((256, 256, 3), dtype=np.uint8)).save(output)
    manifest = {
        "coordinate_space": "geometry_canvas",
        "canvas_size": [256, 256],
        "items": [
            {
                "input": "person/image.jpg",
                "output": "person/image.png",
                "status": "ok",
                "mask_source": "cached_inner_face_mask",
            }
        ],
    }
    (run_root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    records = [
        ImageRecord(path="person/image.jpg", label=0, split="test", class_name="person")
    ]
    assert _validate_run(run_root, records, (256, 256)) == manifest

    manifest["canvas_size"] = [128, 128]
    (run_root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="canvas"):
        _validate_run(run_root, records, (256, 256))


def test_latency_summary_reports_per_image_distribution() -> None:
    result = _summary([1.0, 2.0, 3.0])
    assert result["mean_ms"] == 2.0
    assert result["p50_ms"] == 2.0
    assert result["p95_ms"] == pytest.approx(2.9)
    assert result["throughput_per_second"] == 500.0


def test_fid_distance_is_zero_for_identical_statistics() -> None:
    mean = np.asarray([1.0, 2.0])
    covariance = np.asarray([[2.0, 0.5], [0.5, 1.0]])
    assert _fid_distance((mean, covariance), (mean, covariance)) == pytest.approx(0.0)
