"""One independent FER+ Test run from the verified best checkpoint. No M2 integration."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from facial_recog.core.config import load_runtime_config
from facial_recog.core.utils import write_json
from facial_recog.datasets.ferplus import (
    AUDIT,
    CHECKPOINTS,
    CLASSES,
    CONFIG,
    REPORTS,
    load_samples,
    sha256,
)
from facial_recog.datasets.ferplus_torch import FERPlusDataset
from facial_recog.evaluation.ferplus import (
    ambiguity,
    entropy,
    hard_report,
    paired_gains,
    probabilities,
    scores,
    seven_way,
)
from facial_recog.models.fer import build_fer_model
from scripts.train.m3_plus import verify

ARCHIVE = Path("outputs/reports/val/m3_external_v2/predictions/fer_test.npz")
ARCHIVE_SHA256 = "1f3d9de23e153bcccc9fd5d0321593ea311639976080bd5a9207effedbb3ebdb"
HISTORICAL = {
    "scratch": "scratch_r18_cbam_regularized_v2",
    "pretrained": "pretrained_r34_imagenet_v1",
}


def frozen_m3(rows: list[dict]) -> dict[str, np.ndarray]:
    """Join by exact project path, checking truth and the two full historical matrices."""
    if sha256(ARCHIVE) != ARCHIVE_SHA256:
        raise ValueError("Frozen M3 FER Test predictions changed")
    common = {}
    with np.load(ARCHIVE, allow_pickle=False) as archive:
        paths, labels = archive["paths"], archive["labels"]
        index = {path: i for i, path in enumerate(paths)}
        selected = [index[r["path"]] for r in rows]
        if (
            len(index) != len(paths) or len(set(selected)) != len(rows)
            or not np.array_equal(labels[selected], [int(r["label"]) for r in rows])
        ):
            raise ValueError("Unpaired FER-2013 Test paths or labels")
        for name, experiment in HISTORICAL.items():
            p = probabilities(archive[f"{name}_fer"], 7)
            report = Path(f"outputs/reports/fer/{experiment}_test.json")
            historical = json.loads(report.read_text())
            if hard_report(labels, p)["confusion_matrix"] != historical["confusion_matrix"]:
                raise ValueError(f"Historical M3 matrix mismatch: {name}")
            common[name] = p[selected]
    return common


@torch.inference_mode()
def predict(config: dict, dataset: FERPlusDataset, workers: int) -> np.ndarray:
    model = build_fer_model(config["model"])
    state = torch.load(CHECKPOINTS / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"], strict=True)
    model.cuda().eval()
    loader = DataLoader(
        dataset, batch_size=256, shuffle=False, num_workers=workers, pin_memory=True,
    )
    predictions = []
    for images, _ in loader:
        x = images.cuda(non_blocking=True)
        # Match the historical M3 inference rule: average probabilities, not logits.
        p = 0.5 * (model(x).softmax(1) + model(x.flip((3,))).softmax(1))
        predictions.append(p.cpu().numpy())
    p = probabilities(np.concatenate(predictions), 9)
    return p / p.sum(1, keepdims=True)


def write_predictions(
    output: Path, rows: list[dict], matrices: dict[str, np.ndarray], metrics: dict[str, np.ndarray],
) -> None:
    columns = dict(metrics)
    for prefix, values in matrices.items():
        for j in range(values.shape[1]):
            columns[f"{prefix}_{CLASSES[j]}"] = values[:, j]
    if any(len(v) != len(rows) for v in columns.values()):
        raise ValueError("Unpaired per-image results")
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*rows[0], *columns])
        writer.writeheader()
        for i, row in enumerate(rows):
            writer.writerow({**row, **{k: v[i] for k, v in columns.items()}})


def write_calibration(directory: Path, report: dict) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    fig, axes = plt.subplots(3, 3, figsize=(12, 11), constrained_layout=True)
    fig.suptitle("M3+ v1   |   FER+ Test calibration by vote share", fontsize=16, ha="center")
    fig.supxlabel("Mean predicted probability in bin")
    fig.supylabel("Mean observed vote share in bin")
    with (directory / "calibration.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["class", "source", "lower", "upper", "n", "predicted", "observed"],
        )
        writer.writeheader()
        for name, ax in zip(CLASSES, axes.flat, strict=True):
            for source in ("model", "train_mean"):
                for b in report[source]["per_class"][name]["calibration"]:
                    writer.writerow({"class": name, "source": source, **b})
            stats = report["model"]["per_class"][name]
            baseline = report["train_mean"]["per_class"][name]
            curve = [b for b in stats["calibration"] if b["n"]]
            x, y = [b["predicted"] for b in curve], [b["observed"] for b in curve]
            upper = min(1, max(0.1, np.ceil(max(*x, *y) * 10) / 10))
            ax.plot([0, upper], [0, upper], "--", color="#808b95", lw=1)
            ax.plot(x, y, color="#006e79", lw=1.4)
            ax.scatter(x, y, s=[12 + np.sqrt(b["n"]) for b in curve], color="#006e79", zorder=3)
            ax.scatter(
                baseline["predicted_mean"], stats["target_mean"], marker="X",
                color="#b1430a", edgecolors="white", s=95, zorder=4,
            )
            ax.set_title(name.capitalize(), loc="left", fontsize=12)
            ax.set(xlim=(-0.02 * upper, 1.03 * upper), ylim=(-0.02 * upper, 1.03 * upper))
            ax.set_aspect("equal", adjustable="box")
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_locator(MaxNLocator(nbins=5))
                axis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.grid(color="#e6ecee", lw=.6)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(handles=[
        Line2D([], [], color="#006e79", marker="o", label="M3+ v1"),
        Line2D([], [], color="#b1430a", marker="X", lw=0, label="Train mean"),
        Line2D([], [], color="#808b95", ls="--", label="Ideal"),
    ], loc="upper left", frameon=False, fontsize=8)
    fig.savefig(directory / "calibration.png", dpi=180)
    plt.close(fig)


def evaluate(workers: int) -> None:
    output = REPORTS / "test"
    if output.exists():
        raise FileExistsError(output)
    config = load_runtime_config(CONFIG, "ferplus")
    verified = verify(CHECKPOINTS, config)
    training = json.loads((REPORTS / "training.json").read_text())
    if any(training[k] != v for k, v in verified.items()):
        raise ValueError("Checkpoint or history changed after training")
    cv2.setNumThreads(1)
    _, train = load_samples("train")
    average = train.mean(0)
    audit = json.loads((AUDIT / "audit.json").read_text())
    recorded = audit["actual"]["train"]["mean_distribution"]
    np.testing.assert_allclose(average, [recorded[k] for k in CLASSES], atol=1e-12, rtol=0)
    dataset = FERPlusDataset(config, "test")
    rows, y = dataset.rows, dataset.distributions
    truth = np.array([int(row["label"]) for row in rows])
    votes = np.array([[int(row[f"votes_{c}"]) for c in CLASSES] for row in rows])
    groups = np.array([r["pixel_group"] for r in rows])
    old = frozen_m3(rows)
    p = predict(config, dataset, workers)
    seven = {"m3_plus": seven_way(p), **old}
    baseline = np.broadcast_to(average, y.shape)
    model_report, model_scores = scores(y, p)
    base_report, base_scores = scores(y, baseline)
    report = {
        "experiment": config["experiment"], "classes": CLASSES, "training": verified,
        "evaluation_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True,
        ).strip(),
        "split": "test", "samples": len(rows), "unique_pixel_groups": len(np.unique(groups)),
        "tta": "horizontal flip, mean probabilities", "log_base": "e",
        "model": model_report, "train_mean": base_report,
        "baseline_minus_model": paired_gains(model_scores, base_scores, groups),
        "ambiguity": ambiguity(y, p, votes, average),
        "fer2013": {k: hard_report(truth, v) for k, v in seven.items()},
        "m3_archive_sha256": ARCHIVE_SHA256, "audit_sha256": sha256(AUDIT / "audit.json"),
    }
    json.dumps(report, allow_nan=False)
    output.mkdir(exist_ok=False)
    write_predictions(
        output / "predictions.csv", rows,
        {"target": y, "prediction": p, "train_mean": baseline, **seven},
        {
            **model_scores, **{f"baseline_{k}": v for k, v in base_scores.items()},
            "target_entropy": entropy(y), "predicted_entropy": entropy(p),
            **{f"{k}_label": v.argmax(1) for k, v in seven.items()},
        },
    )
    write_calibration(output, report)
    report["files"] = {f.name: sha256(f) for f in output.iterdir()}
    write_json(output / "summary.json", report)
    for source in ("model", "train_mean"):
        print(source, {k: report[source][k] for k in ("soft_ce", "js", "mse")})
    print("FER-2013 accuracy", {k: v["accuracy"] for k, v in report["fer2013"].items()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    evaluate(parser.parse_args().workers)


if __name__ == "__main__":
    main()
