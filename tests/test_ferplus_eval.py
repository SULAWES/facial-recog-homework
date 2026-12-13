import csv
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import pearsonr, spearmanr

from facial_recog.datasets.ferplus import CLASSES, distributions, sha256
from facial_recog.evaluation.ferplus import (
    ambiguity,
    calibration,
    entropy,
    hard_report,
    paired_gains,
    scores,
    seven_way,
)
from facial_recog.evaluation.utility import mean_js_divergence
from scripts.eval import m3_plus
from scripts.eval.m3_plus_by_label import by_label


def example():
    votes = np.array([
        [0, 0, 0, 8, 1, 0, 0, 0, 1],
        [0, 1, 0, 1, 5, 0, 1, 1, 1],
        [1, 0, 1, 1, 2, 1, 0, 2, 2],
        [0, 0, 0, 8, 1, 0, 0, 0, 0],
    ])
    target = distributions(votes)
    prediction = .7 * target + .3 / 9
    return votes, target, prediction


def test_distribution_scores_reference_and_ties():
    votes, y, p = example()
    result, per_image = scores(y, p)
    assert result["js"] == pytest.approx(mean_js_divergence(y, p))
    np.testing.assert_allclose(per_image["soft_ce"], -(y * np.log(p)).sum(1))
    assert result["mse"] == pytest.approx(((y - p) ** 2).mean())
    assert scores(y, y)[0]["js"] == 0
    assert entropy(y)[0] == entropy(y[:, ::-1])[0]
    for i, name in enumerate(CLASSES):
        stats = result["per_class"][name]
        x, z = y[:, i], p[:, i]
        assert stats["mse"] == pytest.approx(((x - z) ** 2).mean())
        assert stats["predicted_mean"] == pytest.approx(z.mean())
        assert stats["target_mean"] == pytest.approx(x.mean())
        assert stats["pearson"] == pytest.approx(pearsonr(x, z).statistic)
        assert stats["spearman"] == pytest.approx(spearmanr(x, z).statistic)
    # The true vote share varies even when this class is never the largest prediction.
    rare = ambiguity(y, p, votes, p.mean(0))["rare"]["unknown"]
    assert rare["top1"] == 0
    assert rare["by_votes"]["1"]["n"] == 2
    assert rare["by_votes"]["2+"]["prediction"] > rare["by_votes"]["0"]["prediction"]


def test_constant_baseline_and_grouped_bootstrap():
    _, y, p = example()
    train_mean = np.full(9, 1 / 9)
    baseline, base = scores(y, np.broadcast_to(train_mean, y.shape))
    assert baseline["soft_ce"] == pytest.approx(np.log(9))
    for v in baseline["per_class"].values():
        assert v["pearson"] is None and v["spearman"] is None
    json.dumps(baseline, allow_nan=False)
    _, model = scores(y, p)
    gains = paired_gains(model, base, np.zeros(len(y)), draws=20)
    for k in gains:
        delta = float((base[k] - model[k]).mean())
        assert gains[k]["reduction"] == pytest.approx(delta)
        np.testing.assert_allclose(gains[k]["ci95"], [delta, delta])


def test_within_label_diagnostic_groups_by_original_truth():
    votes, y, p = example()
    rows = []
    for label, name in enumerate(CLASSES[:7]):
        for i in range(len(y)):
            row = {"label": str(label), "class_name": name}
            for key, values in (("votes", votes), ("target", y), ("prediction", p)):
                row.update({f"{key}_{c}": str(values[i, j]) for j, c in enumerate(CLASSES)})
            rows.append(row)
    result = by_label(rows)
    assert result["fear"]["n"] == len(y)
    assert result["angry"]["target_mean"]["neutral"] == pytest.approx(y[:, 4].mean())
    assert result["happy"]["unknown"]["spearman"] == pytest.approx(1.0)
    assert result["sad"]["contempt"]["pearson"] == pytest.approx(1.0)
    rows[0]["class_name"] = "unknown"
    with pytest.raises(ValueError, match="FER-2013"):
        by_label(rows)


def test_calibration_includes_boundaries_and_uses_fractional_votes():
    pred = np.array([0., .005, .009, .1, 1.])
    target = np.array([.2, .3, .1, .4, .7])
    curve = calibration(target, pred)
    assert sum(b["n"] for b in curve) == 5
    assert curve[1]["observed"] == pytest.approx(.2)
    assert curve[1]["predicted"] == pytest.approx(.007)
    assert curve[-1]["observed"] == .7
    assert [b["n"] for b in curve if b["lower"] == .1] == [1]
    assert all(b["observed"] is None for b in curve if not b["n"])


def test_conditional_seven_and_hard_labels_are_separate():
    _, y, p = example()
    seven = seven_way(p)
    np.testing.assert_allclose(seven.sum(1), 1)
    np.testing.assert_allclose(seven[:, 4], p[:, 4] / (1 - p[:, 7] - p[:, 8]))
    labels = np.arange(7)
    prediction = np.eye(7)[[0, 1, 2, 3, 4, 4, 6]]
    r = hard_report(labels, prediction)
    assert r["accuracy"] == pytest.approx(6 / 7)
    assert r["macro_f1"] == pytest.approx((5 + 2 / 3) / 7)
    assert r["recall"]["sad"] == 0 and r["confusion_matrix"][5][4] == 1
    with pytest.raises(ValueError):
        hard_report(y, seven)
    with pytest.raises(ValueError, match="zero"):
        seven_way(np.eye(9)[-1:])
    for bad in (p * .5, np.full_like(p, np.nan), seven, p[:-1]):
        with pytest.raises(ValueError):
            scores(y, bad)


def test_frozen_m3_checks_hash_and_pairs_by_path(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    folder = Path("outputs/reports/fer")
    folder.mkdir(parents=True)
    y = np.arange(7)
    p = np.eye(7)
    path = tmp_path / "archive.npz"
    np.savez(path, paths=np.array(list("abcdefg")), labels=y, scratch_fer=p, pretrained_fer=p)
    for name in m3_plus.HISTORICAL.values():
        (folder / f"{name}_test.json").write_text(json.dumps(hard_report(y, p)))
    monkeypatch.setattr(m3_plus, "ARCHIVE", path)
    monkeypatch.setattr(m3_plus, "ARCHIVE_SHA256", sha256(path))
    rows = [{"path": "g", "label": "6"}, {"path": "c", "label": "2"}]
    old = m3_plus.frozen_m3(rows)
    np.testing.assert_array_equal(old["scratch"], p[[6, 2]])
    with pytest.raises(ValueError, match="Unpaired"):
        m3_plus.frozen_m3(rows + rows)
    rows[0]["label"] = "0"
    with pytest.raises(ValueError, match="Unpaired"):
        m3_plus.frozen_m3(rows)
    monkeypatch.setattr(m3_plus, "ARCHIVE_SHA256", "stale")
    with pytest.raises(ValueError, match="changed"):
        m3_plus.frozen_m3(rows)


def test_exports_include_per_image_metrics_and_calibration(tmp_path):
    votes, y, p = example()
    model, per_image = scores(y, p)
    baseline, _ = scores(y, np.full_like(y, 1 / 9))
    m3_plus.write_calibration(tmp_path, {"model": model, "train_mean": baseline})
    with (tmp_path / "calibration.csv").open() as stream:
        bins = list(csv.DictReader(stream))
    assert sum(int(b["n"]) for b in bins) == len(y) * 9 * 2
    assert (tmp_path / "calibration.png").stat().st_size > 0
    output = tmp_path / "predictions.csv"
    rows = [{"row_id": i, "votes_unknown": v[-1]} for i, v in enumerate(votes)]
    m3_plus.write_predictions(output, rows, {"prediction": p, "target": y}, per_image)
    with output.open() as stream:
        saved = list(csv.DictReader(stream))
    assert len(saved) == len(y)
    assert int(saved[2]["votes_unknown"]) == votes[2, -1]
    assert float(saved[2]["target_unknown"]) == y[2, -1]
    assert float(saved[2]["prediction_unknown"]) == p[2, -1]
    assert float(saved[2]["js"]) == per_image["js"][2]
