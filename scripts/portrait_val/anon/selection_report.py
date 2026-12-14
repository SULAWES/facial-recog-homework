"""Post-seal accounting for the D+ proposal budget. No candidate oracle."""

import argparse
from collections import Counter

import numpy as np
from scipy.stats import spearmanr

from ..motion_metrics import Paired, estimate
from ..protocol import check, digest, read, write
from . import contract as c
from . import partners


def summarize(items, control, values, columns):
    boot = Paired(values["labels"], values["weights"])
    if len(items) != len(boot.w):
        raise ValueError("Incomplete selection report")
    candidates = [v for row in items for v in row["proposals"]]
    chosen = [partners.choose(t["proposals"], t["full_index"]) for t in items]
    if chosen != [t["choice"] for t in items]:
        raise ValueError("Selection replay changed")
    slots = [t["A"]["slot"] if "A" in t else 0 for t in items]
    groups = {control: slots, "Dplus": [x["slot"] for x in chosen]}
    report = dict(
        n=len(items),
        attempts=len(candidates),
        map_fallback=sum(int(t["map_fallback"]) for t in candidates),
        repairs=sum(bool(t["repair"]) for t in candidates),
        donor_landmarks=sum(x["donor_landmarks"] for x in chosen),
        change=sum(a != b for a, b in zip(*groups.values(), strict=True)),
        outside_four=sum(x["slot"] >= 4 for x in chosen),
        slot_counts={j: groups["Dplus"].count(j) for j in range(partners.SIZE)},
        points={},
        counts={},
    )
    observations = {}
    for arm, selection in groups.items():
        entries = [v["proposals"][s] for s, v in zip(selection, items, strict=True)]
        if any(
            t[arm]["sha256"] != entry["sha256"] for t, entry in zip(items, entries, strict=True)
        ):
            raise ValueError("Saved output differs from recorded rank")
        count = Counter(v["proxy"] for v in entries)
        report["counts"][arm] = dict(
            distinct=len(count),
            max_use=max(count.values()),
            within=sum(e["independent"]["within_reference"] for e in entries),
            map_fallback=sum(int(e["map_fallback"]) for e in entries),
            missing_shape=sum(not e["independent"]["tracked"] for e in entries),
            repairs=sum(bool(e["repair"]) for e in entries),
        )
        x = [v["independent"] for v in entries]
        arrays = {
            k: [s[k] for s in x]
            for k in ("vit_js", "vote_js", "au", "shape", "gap", "within_reference")
        }
        for k in ("scale", "neck", "extra", "gain", "rms"):
            arrays[k] = [e[k] for e in entries]
        arrays["risk"] = [e["cost"]["privacy"] for e in entries]
        arrays["expression"] = [e["cost"]["expression"] for e in entries]
        for i, k in enumerate(("buffalo_fixed", "casia_fixed", "buffalo_donor", "casia_donor")):
            arrays[k] = [v["cosine"][i] for v in x]
        observations[arm] = {k: np.array(a) for k, a in arrays.items()}
    a, b = observations.values()
    draws = {
        k: {m: boot.ratio(arr) for m, arr in signals.items()} for k, signals in observations.items()
    }
    draws[f"Dplus-{control}"] = {k: draws["Dplus"][k] - draws[control][k] for k in a}
    report["points"] = {label: {k: estimate(v) for k, v in r.items()} for label, r in draws.items()}
    delta = (
        values["cosine"][:, columns.index("Dplus")] - values["cosine"][:, columns.index(control)]
    )
    report["delta_rho"] = float(spearmanr(b["risk"] - a["risk"], delta).statistic)
    return report


def main(run):
    root = c.local(c.BASE / run)
    ev = root / "evaluation"
    completion = read(ev / "completion.json")
    check(root / "frozen.json", completion["frozen"])
    for file, sha in read(root / "frozen.json").items():
        check(root / file, sha)
    check(ev / "predictions.npz", completion["sha256"]["predictions.npz"])
    items = read(root / "selection.json")["items"]
    with np.load(ev / "predictions.npz") as f:
        data = {k: f[k] for k in ("cosine", "weights", "labels")}
        cols = f["columns"].tolist()
        ctrl = "Dfit" if "Dfit" in cols else "First"
        np.testing.assert_array_equal(f["paths"], [t["input"] for t in items])
        for arm in (ctrl, "Dplus"):
            np.testing.assert_array_equal(
                f["png_sha256"][:, cols.index(arm)], [t[arm]["sha256"] for t in items]
            )
    report = summarize(items, ctrl, data, cols)
    report.update(completion=digest(ev / "completion.json"), code=digest(__file__))
    write(root / "selection_report.json", report)
    print(report["counts"], "changed", report["change"], "rho", report["delta_rho"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=c.name)
    main(parser.parse_args().run)
