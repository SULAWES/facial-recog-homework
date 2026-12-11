"""Verify immutable assets, historical posterior replay and report completeness after scoring."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from run import CONFIG, DUAL, read, save

from facial_recog.core.config import load_runtime_config
from facial_recog.evaluation.external_models import digest


def check_equal(actual, expected, context):
    if actual != expected:
        raise ValueError(context)


def acceptance(root):
    assets = read(root / "assets.json")
    lock = digest(root / "assets.json")
    for path, sha in assets["files"].items():
        check_equal(digest(path), sha, f"Frozen asset changed: {path}")
    cfg = load_runtime_config(CONFIG, "external_eval")
    completion = read(root / "summary/results.json")
    for report in ("smoke.json", "phase_one.json", "paired_audit.json"):
        check_equal(read(root / report)["lock"], lock, f"Stale {report}")
    check_equal(completion["lock"], lock, "Stale summary")
    check_equal(set(completion["runs"]), set(assets["runs"]), "Missing result groups")
    replay = set()
    versions = {}
    with np.load(root / "predictions/pins_val.npz") as data:
        orig = dict(data)
    for spec in cfg["joint_configs"]:
        joint = load_runtime_config(spec, "joint_eval")
        source = Path(joint["output"]["report"])
        group = Path(joint["anonymized"]["root"]).name
        history = read(source)
        for row in history["runs"]:
            if row["run"] == "original":
                continue
            key = group + "__" + row["run"]
            actual = completion["runs"][key]
            check_equal(actual["privacy"], row["privacy"], f"M1 privacy drift: {key}")
            check_equal(set(actual["utility"]), set(cfg["evaluators"]), "Missing evaluator")
            file = root / "predictions" / (key + ".npz")
            check_equal(digest(file), actual["sha256"], f"Shard hash changed: {key}")
            archives = {"scratch": source.with_suffix(".npz")}
            if group in ("v6_best", "structure_rgb_best"):
                archives = {n: DUAL / f"{group}_{n}.npz" for n in ("scratch", "pretrained")}
            with np.load(file) as data:
                for n, archive in archives.items():
                    with np.load(archive) as old:
                        np.testing.assert_array_equal(old["paths"], data["paths"])
                        np.testing.assert_array_equal(old["labels"], data["labels"])
                        np.testing.assert_array_equal(
                            old["original_probabilities"], orig[n + "_fer"]
                        )
                        np.testing.assert_array_equal(
                            old[row["run"] + "_probabilities"], data[n + "_fer"]
                        )
                    replay.add((key, n))
                    versions[str(archive)] = digest(archive)
                for n in cfg["evaluators"]:
                    check_equal(
                        int(np.sum(actual["utility"][n]["transition_matrix"])),
                        len(data["paths"]),
                        f"Incomplete transition matrix: {key}/{n}",
                    )
    for f in ("agreement.png", "summary/pareto.png", "summary/utility.png"):
        with Image.open(root / f) as image:
            image.verify()
        with Image.open(root / f) as image:
            if image.convert("L").getextrema()[0] == image.convert("L").getextrema()[1]:
                raise ValueError(f"Empty figure: {f}")
    products = {
        str(p.relative_to(root)): digest(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and not p.name.startswith(".") and p.name != "completion.json"
    }
    return dict(
        status="completed",
        lock=lock,
        frozen_files=len(assets["files"]),
        runs=len(assets["runs"]),
        evaluators=list(cfg["evaluators"]),
        pins_samples=len(orig["labels"]),
        identities=len(np.unique(orig["labels"])),
        exact_historical_run_evaluator_pairs=len(replay),
        privacy_equal=True,
        historical_archives=versions,
        product_sha256=products,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    root = parser.parse_args().report
    save(root / "completion.json", acceptance(root))
