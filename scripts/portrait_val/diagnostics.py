"""Aggregate error analysis of frozen selections. Never emit oracle assignments."""

import csv

import numpy as np

from .evaluate import EVAL
from .geoanon_ceiling import TAU
from .protocol import REPORT, check, read, write


def compare(rows, packet, truth):
    hit = packet["pred_cls"][:, :, 0] == truth[:, 0, None]
    passed = packet["passed"]
    valid = packet["valid"]
    safe = valid & ~packet["top1_hit"].astype(bool) & (packet["cosine"] < TAU)
    ix = np.arange(len(rows))
    summary = {}
    arms = {}
    for name in ("first", "four", "eight"):
        slots = np.array([r["choices"][name]["slot"] for r in rows])
        arms[name] = slots
        chosen = [row["candidates"][j] for row, j in zip(rows, slots, strict=True)]
        errors = np.array(
            [
                np.abs(np.subtract(r["landmarks"], s["landmarks"]))
                for r, s in zip(rows, chosen, strict=True)
                if s["valid"]
            ]
        )
        if len(errors):
            summary[name] = dict(
                n=len(errors),
                brow=float(errors[:, :2].mean()),
                eye=float(errors[:, 2:4].mean()),
                corner=float(errors[:, 4].mean()),
                opening=float(errors[:, 5].mean()),
                internal_au=float(np.mean([r["au_mae"] for r in chosen if r["valid"]])),
                passed=int(passed[ix, slots].sum()),
            )
    four, eight = arms["four"], arms["eight"]
    both = valid[ix, four] & valid[ix, eight]
    a, b = hit[ix, four], hit[ix, eight]
    loss = both & a & ~b
    summary["eight_vs_four"] = dict(
        n=int(both.sum()),
        selected_correction=int((eight >= 4).sum()),
        changed_proxy=int((four != eight % 4).sum()),
        gained=int((both & ~a & b).sum()),
        lost=int(loss.sum()),
        lost_on_correction=int((loss & (eight >= 4)).sum()),
        lost_same_proxy=int((loss & (four == eight % 4)).sum()),
    )
    summary["gate"] = dict(
        rejected=int((valid & ~passed).sum()),
        rejected_but_safe=int((~passed & safe).sum()),
        rejected_safe_and_consistent=int((~passed & safe & hit).sum()),
    )
    for k in (4, 8):
        summary[f"support_{k}"] = dict(
            safe_consistent=int((safe & hit)[:, :k].any(1).sum()),
            passed_safe_consistent=int((safe & hit & passed)[:, :k].any(1).sum()),
        )
    return summary


def main():
    audit = read(REPORT / "review/audit.json")
    check(EVAL / "completion.json", audit["completion"])
    meta = read(EVAL / "completion.json")
    check(REPORT / "selection.json", meta["selection"])
    for path, sha in meta["sha256"].items():
        check(EVAL / path, sha)
    rows = read(REPORT / "selection.json")["items"]
    with np.load(EVAL / "val_candidates.npz") as packet, np.load(EVAL / "predictions.npz") as pred:
        np.testing.assert_array_equal(packet["paths"], pred["paths"])
        detail = compare(rows, packet, pred["original_classes"])
    results = read(EVAL / "results.json")
    table = []
    for name, arm in results["arms"].items():
        redet = arm["redetection"]
        row = dict(
            arm=name,
            attempts=len(rows),
            **{k: v["mean"] for k, v in arm["metrics"].items()},
            detected=redet["detected"],
            redetect_tar=redet["tar_detected"],
            verified_over_all=redet["verified_over_all"],
        )
        for model, info in arm["m3"].items():
            for k in ("ecr", "macro_ecr"):
                row[f"{model}_{k}"] = info[k]
        table.append(row)
    with (REPORT / "summary.csv").open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    write(REPORT / "diagnostics.json", detail)
    print(detail)


if __name__ == "__main__":
    main()
