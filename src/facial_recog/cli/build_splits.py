from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from facial_recog.core.config import load_runtime_config, project_path
from facial_recog.core.utils import write_json
from facial_recog.datasets.manifest import ImageRecord, write_manifest
from facial_recog.preprocessing.splits import (
    assert_no_cluster_leakage,
    build_celebahq_records,
    build_fer_records,
    build_pins_records,
)


def _summary(records: list[ImageRecord]) -> dict[str, object]:
    return {
        "samples": len(records),
        "classes": len({record.label for record in records if record.label >= 0}),
        "splits": dict(sorted(Counter(record.split for record in records).items())),
    }


def build_all(config_path: str | Path, project_root: str | Path | None = None) -> dict[str, object]:
    root = Path(project_root).resolve() if project_root else Path.cwd().resolve()
    config = load_runtime_config(project_path(config_path, root), "data")
    seed = int(config["seed"])
    report: dict[str, object] = {"seed": seed, "datasets": {}}

    pins = config["pins"]
    pins_records = build_pins_records(
        project_path(pins["root"], root),
        ratios=tuple(float(value) for value in pins["split_ratio"]),
        hamming_threshold=int(pins["phash_hamming_threshold"]),
        seed=seed,
    )
    assert_no_cluster_leakage(pins_records)
    write_manifest(project_path(pins["manifest"], root), pins_records)
    report["datasets"]["pins"] = _summary(pins_records)

    celebahq = config["celebahq"]
    celebahq_records = build_celebahq_records(
        project_path(celebahq["root"], root),
        train_size=int(celebahq["train_size"]),
        seed=seed,
    )
    write_manifest(project_path(celebahq["manifest"], root), celebahq_records)
    report["datasets"]["celebahq"] = _summary(celebahq_records)

    fer = config["fer2013"]
    fer_records = build_fer_records(
        project_path(fer["root"], root),
        classes=[str(value) for value in fer["classes"]],
        train_ratio=float(fer["train_ratio"]),
        seed=seed,
    )
    write_manifest(project_path(fer["manifest"], root), fer_records)
    report["datasets"]["fer2013"] = _summary(fer_records)

    report_path = root / "data/processed/split_summary.json"
    write_json(report_path, report)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build deterministic manifests for all datasets")
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--project-root", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = build_all(args.config, args.project_root)
    import json

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
