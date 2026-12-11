"""Verify paired sample counts, pinned historical assets and metrics before publishing a table."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from facial_recog.cli.eval_joint import _eligible_records, _validate_run
from facial_recog.core.config import load_runtime_config
from facial_recog.datasets.manifest import selected_indices
from facial_recog.evaluation.external_models import digest
from facial_recog.evaluation.utility import expression_consistency

HISTORY = Path("outputs/reports/val/m3_external_v2")


def read(path):
    return json.loads(path.read_text())


def check_frozen(path, files):
    if digest(path) != files[str(path)]:
        raise ValueError(f"Historical asset has changed: {path}")


def audit(report, selection):
    config = load_runtime_config(report / "joint.yaml", "joint_eval")
    d = config["data"]
    full, missing = _eligible_records(
        Path(d["manifest"]), Path(d["geometry_root"]), "val", "skip", None
    )
    indices = selected_indices(selection, full) if selection else list(range(len(full)))
    records = [full[i] for i in indices]
    paths = [r.path for r in records]
    lock = HISTORY / "assets.json"
    completion = read(HISTORY / "completion.json")
    if digest(lock) != completion["lock"]:
        raise ValueError("Historical inventory changed")
    files = read(lock)["files"]
    check_frozen(Path(config["models"]["identity"]["checkpoint"]), files)
    check_frozen(Path("configs/eval/external_val.yaml"), files)
    joint = read(report / "joint.json")
    threshold = joint["far_calibration"]["threshold"]
    m3 = read(report / "five_m3_redetected.json")
    au = read(report / "au.json")
    if not (
        m3["threshold"] == threshold
        and m3["samples"] == au["samples"] == joint["samples"] == len(paths)
    ):
        raise ValueError("Evaluation denominator or threshold differs")
    names = load_runtime_config("configs/eval/external_val.yaml", "external_eval")["evaluators"]
    summaries = []
    reference = HISTORY / "predictions/pins_val.npz"
    if digest(reference) != completion["product_sha256"]["predictions/pins_val.npz"]:
        raise ValueError("Original M3 archive changed")
    with (
        np.load(report / "joint.npz") as j,
        np.load(report / "au.npz") as a,
        np.load(reference) as orig,
    ):
        np.testing.assert_array_equal(j["paths"], paths)
        np.testing.assert_array_equal(a["paths"], paths)
        np.testing.assert_array_equal(orig["paths"][indices], paths)
        for name in config["anonymized"]["runs"]:
            folder = Path(config["anonymized"]["root"]) / name
            manifest = _validate_run(
                folder, records, canvas_size=(256, 256), require_exact_subset=True
            )
            images = hashlib.sha256()
            for r in records:
                png = folder / Path(r.path).with_suffix(".png")
                if manifest["method"] != "geoanon":
                    check_frozen(png.resolve().relative_to(Path.cwd()), files)
                images.update(bytes.fromhex(digest(png)))
            result = next(row for row in joint["runs"] if row["run"] == name)
            tar = np.mean(j[name + "_cosine"] >= threshold)
            np.testing.assert_allclose(tar, result["privacy"]["paired_tar_at_val_far"])
            mae = np.abs(a[name + "_prediction"] - a["target_au"]).mean()
            np.testing.assert_allclose(mae, au["runs"][name]["raw_au_mae"])
            det = m3["results"][name]["redetected"]
            ix = det["indices"]
            if (
                ix != sorted(set(ix))
                or det["detected"] != len(ix)
                or {x["input"] for x in det["failures"]} != set(paths) - {paths[i] for i in ix}
            ):
                raise ValueError("Re-detection sample accounting differs")
            passed = int(np.sum(np.asarray(det["cosine"]) >= threshold))
            np.testing.assert_allclose(passed / len(paths), det["verified_over_all"])
            row = dict(
                run=name,
                samples=len(records),
                generation_failures=manifest.get("failed", 0),
                tar=tar,
                top1=result["privacy"]["closed_set"]["top1"],
                top5=result["privacy"]["closed_set"]["top5"],
                cosine=result["privacy"]["paired_cosine_mean"],
                au_mae=float(mae),
                detected=len(ix),
                redetect_tar=det["tar_detected"],
                verified_over_all=det["verified_over_all"],
                mean_ms=manifest["mean_latency_ms"],
                peak_allocated_mib=manifest.get("peak_allocated_mib"),
                png_lock=images.hexdigest(),
            )
            with np.load(report / "predictions" / (name + ".npz")) as pred:
                np.testing.assert_array_equal(pred["paths"], paths)
                for n in names:
                    field = n + "_fer"
                    metrics = expression_consistency(orig[field][indices], pred[field])
                    for k in ("ecr", "macro_ecr"):
                        np.testing.assert_allclose(metrics[k], m3["results"][name]["m3"][n][k])
                        row[n + "_" + k] = metrics[k]
            summaries.append(row)
    with (report / "summary.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    (report / "completion.json").write_text(
        json.dumps(
            dict(
                geometry_eligible=len(full),
                missing_geometry=missing,
                samples=len(paths),
                threshold=threshold,
                sample_order_sha256=hashlib.sha256("\n".join(paths).encode()).hexdigest(),
                frozen_assets_lock=completion["lock"],
                summary_sha256=digest(report / "summary.csv"),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--selection", type=Path)
    args = parser.parse_args()
    audit(args.report, args.selection)
