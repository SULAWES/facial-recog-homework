import hashlib
import json

import numpy as np
import pytest

from scripts.portrait_val.e0 import audit, files, report, score, verify, viewer


def example():
    # Two gallery identities, three inputs and two independent expression outcomes.
    labels = np.array([0, 1, 1])
    probes = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    cls = np.array([[0, 1, 0], [1, 1, 1], [0, 0, 0]])
    gal = np.eye(2)
    hits = labels[:, None] == probes
    seen = np.ones_like(hits)
    seen[0, 2] = False
    return dict(
        valid=np.ones_like(hits),
        detected=seen,
        features=gal[probes],
        original_features=gal[labels],
        gallery=gal,
        labels=labels,
        models=["scratch"],
        scratch=gal[cls],
        original_classes=cls[:, :1],
        pred_cls=cls[:, :, None],
        top1_hit=hits,
        cosine=hits.astype(float),
        threshold=0.3777791306581295,
        edges=np.zeros((3, 3, 2)),
        weights=np.ones(3),
        columns=score.ARMS,
    )


def test_fixed_events_preserve_redetection_failures_and_cluster_pairs():
    z = example()
    events = report.events(z)
    independent = verify.independent(z)
    for k, y in independent.items():
        np.testing.assert_array_equal(events[k], y)
    result = report.group(z, events, np.ones(3, bool))
    assert result["identities"] == 2 and result["n"] == 3
    assert result["counts"]["E0"] == dict(
        valid=3, fail=0, ecr=3, tar=1, top1=1, joint=2, either=1, miss=1
    )
    assert result["counts"]["Dplus"]["joint"] == 1
    assert result["metrics"]["joint"]["only_E0"] == 2
    assert result["metrics"]["joint"]["only_Dplus"] == 1
    verify.check_intervals(independent, z["labels"], result)
    result["metrics"]["tar"]["E0"]["ci95"][0] += 0.02
    with pytest.raises(AssertionError):
        verify.check_intervals(independent, z["labels"], result)


def test_missing_output_has_no_denominator_credit_and_no_fallback(tmp_path):
    z = example()
    z["valid"][0, 2] = False
    z["features"][0, 2] = 0
    z["edges"][0, 2] = np.nan
    ev = report.events(z)
    g = report.group(z, ev, np.ones(3, bool))
    assert g["counts"]["E0"]["fail"] == 1 and not ev["joint"][0, 2]
    assert g["counts"]["E0"]["miss"] == 0
    assert g["metrics"]["ecr"]["E0"]["mean"] == pytest.approx(2 / 3)
    assert g["metrics"]["joint"]["E0"]["mean"] == pytest.approx(1 / 3)
    assert g["metrics"]["tar"]["pairs"] == 2
    assert g["metrics"]["tar"]["E0"]["mean"] == 0.5
    row = dict(index=3, box=[], five=[], Dplus={"png": "abc.png"})
    t = dict(files={"source.png": "sha"}, ok=False)
    views = score.views([t], [(row, None)], tmp_path)
    assert views[0]["candidates"][2] == {}
    assert "source.png" in views[0]["candidates"][0]["png"]


def test_equal_to_threshold_is_leak_even_if_top1_misses():
    z = example()
    z["threshold"] = 0.0
    ev = report.events(z)
    assert not ev["top1"][0, 2]
    assert ev["tar"].all() and not ev["joint"].any()


def test_model_load_blocked_by_missing_freeze(tmp_path, monkeypatch):
    monkeypatch.setattr(files, "folders", lambda _: (tmp_path, tmp_path / "images"))
    with pytest.raises(FileNotFoundError, match="frozen.json"):
        score.measure("missing")
    assert not (tmp_path / "evaluation").exists()


def test_original_target_is_witnessed_by_native_blend_only():
    targets = np.arange(3 * 3 * 2 * 2, dtype=np.float32).reshape(3, 3, 2, 2) / 36
    m = np.array([[[[0, 1], [0.1, 0.2]]]], np.float32)
    raw = np.ones((1, 3, 2, 2), np.float16)
    v = dict(mask=m, unmixed=raw, output=raw * m + (1 - m) * targets[1])
    assert audit.unique_target(v, targets, 1)["target_max_error"] < 1e-6
    with pytest.raises(ValueError, match="not unique"):
        audit.unique_target(v, targets, 0)
    with pytest.raises(ValueError, match="not unique"):
        audit.unique_target(v, np.stack([targets[1]] * 3), 1)


def test_lens_gap_requires_opaque_pixels_of_the_eye():
    points = np.zeros((478, 2))
    for j, indices in enumerate(audit.EYE_CONTOURS):
        points[list(indices)] = np.stack(
            (
                np.arange(9) + 2 + 12 * (j // 2),
                8 + (-1) ** j * np.array([0, 1, 2, 2, 3, 2, 2, 1, 0]),
            ),
            axis=1,
        )
    alpha = np.full((24, 24), 255, np.uint8)
    mix = alpha.copy()
    mix[:, :12] = 0
    left, right = audit.eye_coverage(points, alpha, mix)
    assert left["opaque_no_detail"] == left["pixels"] > 0
    assert right["opaque_no_detail"] == 0 and right["mean_mix"] == 1
    assert audit.eye_coverage(points, alpha * 0, mix)[0]["mean_mix"] is None


def test_export_rejects_mutations_and_escapes_page_data(tmp_path):
    rows = [
        dict(index=f"{i:03}", group="random32" if i < 32 else "diagnostic20") for i in range(52)
    ]
    raw = viewer.page(dict(cases=rows, note="</script><script>bad()"))
    assert b"</script><script>bad()" not in raw and b"@@DATA@@" not in raw
    (tmp_path / "cases.json").write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    manifest = json.dumps({"sha256": {"cases.json": sha}}).encode()
    (tmp_path / "manifest.json").write_bytes(manifest)
    expected = hashlib.sha256(manifest).hexdigest()
    assert viewer.verify(tmp_path, expected)["sha256"]["cases.json"] == sha
    (tmp_path / "cases.json").write_bytes(raw + b" ")
    with pytest.raises(ValueError):
        viewer.verify(tmp_path, expected)
