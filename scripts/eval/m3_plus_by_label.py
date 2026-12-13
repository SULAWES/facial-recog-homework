"""Post-hoc diagnostics within original hard classes, using only frozen M3+ Test outputs."""

from __future__ import annotations

import csv
import json

import numpy as np

from facial_recog.datasets.ferplus import CLASSES, REPORTS, distributions, sha256
from facial_recog.evaluation.ferplus import correlation, entropy, probabilities


def by_label(rows: list[dict]) -> dict:
    def matrix(prefix, dtype=float):
        return np.array([[r[f"{prefix}_{c}"] for c in CLASSES] for r in rows], dtype=dtype)

    labels = np.array([int(r["label"]) for r in rows])
    if set(labels) != set(range(7)) or any(
        CLASSES[int(r["label"])] != r["class_name"] for r in rows
    ):
        raise ValueError("Inconsistent FER-2013 label or missing class")
    y = distributions(matrix("votes", int))
    np.testing.assert_array_equal(y, matrix("target"))
    p = probabilities(matrix("prediction"), 9)
    result = {}
    for i, name in enumerate(CLASSES[:7]):
        mask = labels == i
        target, predicted = y[mask], p[mask]
        result[name] = {
            "n": int(mask.sum()),
            "target_mean": dict(zip(CLASSES, target.mean(0).tolist(), strict=True)),
            "prediction_mean": dict(zip(CLASSES, predicted.mean(0).tolist(), strict=True)),
            "entropy": correlation(entropy(target), entropy(predicted)),
            **{CLASSES[j]: correlation(target[:, j], predicted[:, j]) for j in (7, 8)},
        }
    return result


def main() -> None:
    folder = REPORTS / "test"
    summary = json.loads((folder / "summary.json").read_text())
    predictions = folder / "predictions.csv"
    digest = sha256(predictions)
    if digest != summary["files"][predictions.name] or tuple(summary["classes"]) != CLASSES:
        raise ValueError("Test predictions or class order changed")
    with predictions.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != summary["samples"] or any(r["split"] != "test" for r in rows):
        raise ValueError("Incomplete or mixed Test records")
    report = {"predictions_sha256": digest, "by_fer2013_label": by_label(rows)}
    with (REPORTS / "by_label.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, sort_keys=True, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
