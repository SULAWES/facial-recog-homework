"""A mandatory early exit and a fail-closed gate for staged cGAN training."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from facial_recog.core.config import load_runtime_config
from facial_recog.core.utils import write_json


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class EpochDiagnosticGate:
    def __init__(self, settings: dict, baseline_history: list[dict], provenance: dict) -> None:
        self.settings = dict(settings)
        self.epoch = settings["epoch"]
        self.baseline_history = baseline_history
        self.contract = {"settings": self.settings, **provenance}
        self._row(baseline_history)

    @classmethod
    def from_config(cls, root: Path, config: dict) -> EpochDiagnosticGate:
        settings = config["training"]["diagnostic_gate"]
        path = root / settings["baseline_config"]
        baseline = load_runtime_config(path, "cgan")
        for key in (
            "seed", "precision", "data", "aux_identity", "aux_au", "composition",
            "evaluation", "augmentation", "alpha", "optimizers", "ada",
        ):
            if config[key] != baseline[key]:
                raise ValueError(f"Diagnostic baseline protocol differs: {key}")
        for key in ("epochs", "batch_size", "validation_batch_size", "workers"):
            if config["training"][key] != baseline["training"][key]:
                raise ValueError(f"Diagnostic baseline budget differs: {key}")
        if config["output"]["alphas"] != baseline["output"]["alphas"]:
            raise ValueError("Diagnostic baseline alpha grid differs")
        history_path = root / baseline["output"]["checkpoint_dir"] / "history.json"
        return cls(settings, json.loads(history_path.read_text()), {
            "baseline_config_sha256": file_sha256(path),
            "baseline_history_sha256": file_sha256(history_path),
            "protocol": "same_epoch_three_alpha_internal_val",
        })

    def _row(self, history: list[dict]) -> dict:
        matches = [row for row in history if row["epoch"] == self.epoch]
        if len(matches) != 1:
            raise ValueError("Diagnostic gate requires exactly one matching epoch")
        row = matches[0]["validation"]
        if set(row["by_alpha"]) != {"0.0", "0.5", "1.0"}:
            raise ValueError("Diagnostic gate requires all three validation alphas")
        for values in row["by_alpha"].values():
            if any(not math.isfinite(values[k]) for k in ("source_cosine", "target_cosine", "au")):
                raise ValueError("Diagnostic gate encountered non-finite validation metrics")
        return row

    @staticmethod
    def metrics(row: dict) -> dict:
        return {
            alpha: {key: values[key] for key in ("source_cosine", "target_cosine", "au")}
            for alpha, values in row["by_alpha"].items()
        }

    def evaluate(self, history: list[dict]) -> dict[str, Any]:
        candidate, baseline = self._row(history), self._row(self.baseline_history)
        for key in ("source_samples", "samples"):
            if candidate[key] != baseline[key]:
                raise ValueError("Diagnostic gate validation sample counts differ")
        for alpha in baseline["by_alpha"]:
            if candidate["by_alpha"][alpha]["samples"] != baseline["by_alpha"][alpha]["samples"]:
                raise ValueError("Diagnostic gate per-alpha sample counts differ")
        source = candidate["by_alpha"]["0.5"]["source_cosine"]
        raw_au = candidate["by_alpha"]["1.0"]["au"]
        au_limit = baseline["by_alpha"]["1.0"]["au"] * self.settings["max_high_au_ratio"]
        failures = []
        if source > self.settings["max_mid_source_cosine"]:
            failures.append("mid_alpha_source_cosine_above_limit")
        if raw_au > au_limit:
            failures.append("high_alpha_raw_au_above_baseline_limit")
        best = min(self.baseline_history, key=lambda row: row["validation"]["total"])
        last = self.baseline_history[-1]
        return {
            "epoch": self.epoch,
            "passed": not failures,
            "status": "passed_paused" if not failures else "failed_stopped",
            "failures": failures,
            "contract": self.contract,
            "candidate": self.metrics(candidate),
            "baseline_same_epoch": self.metrics(baseline),
            "candidate_minus_baseline": {
                a: {k: v - self.metrics(baseline)[a][k] for k, v in row.items()}
                for a, row in self.metrics(candidate).items()
            },
            "thresholds": {
                "mid_alpha_source_cosine": self.settings["max_mid_source_cosine"],
                "high_alpha_raw_au": au_limit,
                "high_alpha_raw_au_ratio": self.settings["max_high_au_ratio"],
            },
            "baseline_reference": {
                name: {"epoch": row["epoch"], "metrics": self.metrics(row["validation"])}
                for name, row in (("best", best), ("last", last))
            },
        }

    def save_report(self, history: list[dict], directory: Path) -> dict:
        report = self.evaluate(history)
        report["checkpoints"] = {
            name: file_sha256(directory / name)
            for name in ("best.pt", "last.pt", f"diagnostic_epoch_{self.epoch:03d}.pt")
        }
        write_json(directory / "diagnostic_gate.json", report)
        return report

    def require_pass(self, history: list[dict]) -> None:
        if not self.evaluate(history)["passed"]:
            raise ValueError("Diagnostic gate failed; continuation beyond the gate is forbidden")
