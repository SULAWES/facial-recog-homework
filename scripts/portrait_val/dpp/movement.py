"""Post-hoc, identity-paired comparison of expression geometry and seam contrast."""

import argparse
import csv

import numpy as np

from ..anon import boundary
from ..anon import contract as c
from ..evaluate import CLASSES
from ..motion_metrics import Paired, estimate
from ..protocol import check, digest, read, write
from . import measure, report, signals

CHANNELS = ("fixed", "native", "blend", "tracked", "presence", "contrast")
REGIONS = {
    "EAR": ["ear_l", "ear_r"],
    "gaze_x": ["look_x_l", "look_x_r"],
    "gaze_y": ["look_y_l", "look_y_r"],
    "corner": ["corner_l", "corner_r"],
    "opening": ["open"],
    **signals.GROUPS,
}
BLEND = {
    "lids": ("eyeBlink", "eyeSquint", "eyeWide"),
    "gaze": ("eyeLook",),
    "brows": ("brow",),
    "nose": ("nose",),
    "mouth": ("jaw", "mouth"),
}


def join(base, pieces):
    names = pieces[0]["columns"]
    for part in [base, *pieces]:
        np.testing.assert_array_equal(part["blend_labels"], base["blend_labels"])
        if part is not base:
            np.testing.assert_array_equal(part["columns"], names)
    ix = np.concatenate([t["full_index"] for t in pieces])
    np.testing.assert_array_equal(np.sort(base["full_index"]), np.arange(2604))
    source = np.argsort(base["full_index"])[ix]
    np.testing.assert_array_equal(base["full_index"][source], ix)
    if len(set(ix)) != len(ix):
        raise ValueError("Duplicate row")
    if tuple(base["columns"]) != measure.REFERENCE:
        raise ValueError("Wrong baseline arm")
    merged = dict(
        full_index=ix, columns=np.r_[base["columns"], names], visible=base["visible"][source],
        blend_labels=base["blend_labels"],
    )
    for k in CHANNELS:
        rows = np.concatenate([p[k] for p in pieces])
        merged[k] = np.concatenate([base[k][source], rows], axis=1)
    return merged


def regional(d):
    valid = d["tracked"].copy()
    kept = np.array([not s.endswith("_layer") for s in d["columns"]])
    common = valid[:, kept].all(1)
    labels = d["blend_labels"].tolist()
    error = {}
    for kind in ("fixed", "native"):
        raw = d[kind]
        diff = np.abs(raw - raw[:, :1])
        for name, fields in REGIONS.items():
            indices = [signals.NAMES.index(k) for k in fields]
            error[f"{kind}.{name}"] = diff[:, :, indices].mean(2)
    all_blend = []
    for region, prefix in BLEND.items():
        cols = [i for i, label in enumerate(labels) if label.startswith(prefix)]
        if not cols:
            raise ValueError(f"Missing {region} blendshapes")
        all_blend += cols
        features = d["blend"][:, :, cols]
        error["blend." + region] = np.abs(features - features[:, :1]).mean(2)
    selected = d["blend"][:, :, all_blend]
    error["blend.combined"] = np.abs(selected - selected[:, :1]).mean(2)
    return error, common, kept


def summarize(d, identities, weights, classes):
    names = d["columns"].tolist()
    if len(names) != len(set(names)) or names[:2] != list(measure.REFERENCE):
        raise ValueError("Unexpected comparison")
    boot = Paired(identities, weights)
    hard = np.isin(classes, [CLASSES.index(k) for k in report.HARD])
    error, common, kept = regional(d)
    visible = d["visible"]
    masks = dict(
        fixed=np.ones(len(common), bool), native=common, blend=common,
        iris_visible=visible[:, 6:10].mean(1) > 0.50,
    )
    comparisons, before, coverage = {}, {}, {}

    def paired(values, i, j, mask):
        left, right = (boot.ratio(values[:, a], mask) for a in (i, j))
        return dict(
            n=int(mask.sum()), before=estimate(left), after=estimate(right),
            change=estimate(right - left),
        )

    for j, name in enumerate(names):
        coverage[name] = dict(
            n=int(d["tracked"][:, j].sum()),
            low_presence=int((d["presence"][:, j] < 0.5).sum()),
        )
        if j < 2 or not kept[j]:
            continue
        comparisons[name] = {}
        for key, values in error.items():
            mask = masks[key.split(".")[0]]
            comparisons[name][key] = paired(values, 1, j, mask)
            if key in ("fixed.EAR", "fixed.iris", "fixed.brows", "fixed.opening",
                       "fixed.nose", "blend.combined"):
                comparisons[name]["hard." + key] = paired(values, 1, j, mask & hard)
            if key.endswith(".iris"):
                comparisons[name]["visible." + key] = paired(
                    values, 1, j, mask & masks["iris_visible"]
                )
        layer = name + "_layer"
        if layer in names:
            i = names.index(layer)
            before[name] = {
                k: paired(values, i, j, masks["fixed"])
                for k, values in error.items() if k.startswith("fixed.")
            }
            before[name]["tracking"] = paired(d["tracked"], i, j, masks["fixed"])
    components = {}
    for i, key in enumerate(signals.NAMES):
        values = d["fixed"][:, :, i]
        delta = np.abs(values - values[:, :1])
        components[key] = {
            k: float(np.average(delta[:, j], weights=weights))
            for j, k in enumerate(names) if j and kept[j]
        }
    return dict(
        n=len(weights), native_common=int(common.sum()),
        visible_iris=int(masks["iris_visible"].sum()),
        track=coverage, versus_Dplus=comparisons, composite_minus_layer=before,
        contrast=boundary.summarize(d["contrast"][:, kept], d["columns"][kept].tolist(), boot),
        fixed_mae=components,
    )


def matched(baseline, parts):
    base, _ = measure.load(baseline)
    pieces, labels, weights, classes = [], [], [], []
    previous = None
    for key in parts:
        item, stamp = measure.load(key)
        exp = stamp["run"]
        panel, _ = report.verified(exp)
        if read(c.BASE / exp / "frozen.json")["prior"] != previous:
            raise ValueError("Unmatched development and complement")
        previous = exp
        np.testing.assert_array_equal(item["full_index"], panel["full_index"])
        pieces.append(item)
        labels.append(panel["labels"])
        weights.append(panel["weights"])
        classes.append(panel["original_classes"][:, 0])
    merged = join(base, pieces)
    w = np.concatenate(weights) if len(parts) == 1 else np.ones(2604)
    if len(w) != len(merged["full_index"]):
        raise ValueError("Wrong sample count")
    return merged, np.concatenate(labels), w, np.concatenate(classes)


def main(name, baseline, parts):
    if len(parts) not in (1, 2):
        raise ValueError("Expected dev or dev plus remaining Val")
    sources = {
        k: digest(c.local(c.BASE / k / "evaluation/complete.json")) for k in [baseline, *parts]
    }
    metrics = summarize(*matched(baseline, parts))
    dest = c.local(c.BASE / name / "evaluation")
    dest.mkdir(exist_ok=False, parents=True)
    write(dest / "movement.json", metrics)
    with (dest / "movement.csv").open("x") as f:
        w = csv.writer(f)
        w.writerow(["comparison", "arm", "measure", "n", "before", "after", "delta", "lo", "hi"])
        for family in ("versus_Dplus", "composite_minus_layer"):
            for key, values in metrics[family].items():
                for measure_name, r in values.items():
                    delta = r["change"]
                    w.writerow([
                        family, key, measure_name, r["n"], r["before"]["mean"], r["after"]["mean"],
                        delta["mean"], *(delta["ci95"] or ["", ""]),
                    ])
    for k, sha in sources.items():
        check(c.BASE / k / "evaluation/complete.json", sha)
    write(dest / "complete.json", dict(
        sources=sources, code=digest(__file__),
        sha256={k: digest(dest / k) for k in ("movement.json", "movement.csv")},
    ))
    print(metrics["track"], "common native", metrics["native_common"])
    for key, values in metrics["versus_Dplus"].items():
        print(key, {k: round(values[k]["change"]["mean"], 6)
                    for k in ("fixed.EAR", "fixed.iris", "fixed.mouth", "blend.combined")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", type=c.name)
    parser.add_argument("parts", type=c.name, nargs="+")
    parser.add_argument("--baseline", type=c.name, default="dpp_act_base")
    args = parser.parse_args()
    main(args.name, args.baseline, args.parts)
