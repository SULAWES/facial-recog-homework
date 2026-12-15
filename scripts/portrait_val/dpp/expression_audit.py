"""Post-seal movement audit. No labels or per-source records in the output."""

import argparse
import time

import numpy as np

from facial_recog.evaluation.external_models import AUS

from ..anon import contract as c
from ..motion_metrics import Paired, estimate
from ..protocol import check, digest, read, write
from . import movement, report, signals

# All definitions use source-only regions, before looking at the generated errors.
COMPARISONS = [
    ("Dplus", "Same"), ("Dplus", "Legacy"), ("Dplus", "Balanced"), ("Balanced", "Refined"),
    ("Dplus", "Refined"), ("Dplus", "Fast"), ("Dplus", "Scout"),
    ("Scout", "ScoutEye"), ("Dplus", "ScoutEye"),
]
PAIRS = (
    ("upper", (1, 2, 4), "brows"),
    ("eye", (5, 6), "EAR"),
    ("wide", (5,), "EAR"),
    ("nose_lip", (9, 10), "nose"),
    ("corner", (12, 15), "corner"),
    ("open", (25, 26), "opening"),
)


def metrics_changed(boot, before, after, mask):
    diff = boot.ratio(after - before, mask)
    return dict(
        n=int(mask.sum()), before=float(boot.ratio(before, mask)[0]) if mask.any() else None,
        after=float(boot.ratio(after, mask)[0]) if mask.any() else None,
        change=estimate(diff), improved=estimate(boot.ratio(after < before, mask)),
    )


def association(boot, a, b, valid):
    """Pearson over images and each of the same subject-level bootstrap draws."""
    x, y = a.astype(float), b.astype(float)
    u, v, xx, yy, xy = [boot.ratio(t, valid) for t in (x, y, x*x, y*y, x*y)]
    den = np.sqrt(np.clip(xx - u*u, 0, None) * np.clip(yy - v*v, 0, None))
    corr = np.divide(xy - u*v, den, where=den > 1e-15, out=np.full_like(den, np.nan))
    keep = valid & (a > 0)
    return dict(
        n=int(valid.sum()), decreased=int(keep.sum()), geom_decreased=int(((b > 0) & keep).sum()),
        conditional=estimate(boot.ratio(b > 0, keep)), pearson=estimate(corr),
    )


def stresses(data):
    """Use native geometry, whose detection and crop differ from the fixed training ROI."""
    raw = data["native"].astype(float)

    def get(k):
        return raw[:, :, signals.NAMES.index(k)]

    eyelid = np.stack([get("ear_l"), get("ear_r")], 2)
    mean = eyelid.mean(2)
    iris = np.stack([get("look_x_l"), get("look_x_r")], 2).mean(2)
    asym = get("ear_r") - get("ear_l")
    brow_diff = get("outer_r") - get("outer_l")
    opening = get("open")
    pucker = data["blend"][:, :, data["blend_labels"].tolist().index("mouthPucker")]
    original = data["tracked"][:, 0]
    reliable = original & (data["visible"][:, 6:10].mean(1) > 0.5)
    result = {}
    for name, value, flag in (
        ("narrow", mean, "low"), ("wide", mean, "high"), ("asymmetric", asym, "abs"),
        ("side_gaze", iris, "abs"), ("brow_difference", brow_diff, "abs"),
        ("mouth_open", opening, "high"), ("pucker", pucker, "high"),
    ):
        eligible = reliable if name == "side_gaze" else original
        source = value[:, 0]
        size = np.abs(source) if flag == "abs" else (-source if flag == "low" else source)
        if not eligible.any() or not np.isfinite(size[eligible]).all():
            raise ValueError("Missing reference reliability")
        threshold = np.quantile(size[eligible], 0.9)
        mask = eligible & (size >= threshold)
        result[name] = (mask, value, flag == "abs", float(threshold))
    return result


def comparison(data, errors, common, au, segments, boot, old, new):
    before, after = (data["columns"].tolist().index(arm) for arm in (old, new))
    # Native statistics require the same valid set for all retained arms.
    result = {}
    for name, (mask, values, signed, limit) in segments.items():
        eligible = common & mask
        error = np.abs(values - values[:, :1])
        entry = metrics_changed(boot, error[:, before], error[:, after], eligible)
        if signed:
            agree = np.sign(values) == np.sign(values[:, :1])
            entry["direction"] = metrics_changed(
                boot, agree[:, before].astype(float), agree[:, after].astype(float), eligible,
            )
            # For direction agreement, larger values are better.
            entry["direction"].pop("improved")
        entry.update(source_count=int(mask.sum()), cutoff=limit)
        result[name] = entry
    changes = {}
    for key, channels, region in PAIRS:
        ids = [AUS.index(f"AU{k:02}") for k in channels]
        prior = au[old][:, ids].mean(1)
        current = au[new][:, ids].mean(1)
        g = errors["native." + region].astype(float)
        related = association(boot, prior - current, g[:, before] - g[:, after], common)
        changes[key] = dict(
            au=metrics_changed(boot, prior, current, common),
            geometry=metrics_changed(boot, g[:, before], g[:, after], common),
            related=related,
        )
    return dict(stresses=result, regional=changes)


def collect(tag, extra, dev):
    prefix = tag + ("_eye" if extra else "")
    parts = [prefix + "_act_dev"] + ([] if dev else [prefix + "_act_more"])
    data, ids, w, y = movement.matched("dpp_act_base", parts)
    closed = {}
    for part in ["dpp_act_base", *parts]:
        f = c.BASE / part / "evaluation/complete.json"
        closed[str(f)] = digest(f)
    records = []
    for part in parts:
        stamp = read(c.BASE / part / "evaluation/complete.json")
        run = stamp["run"]
        f = c.BASE / run / "evaluation/completion.json"
        if stamp["seal"] != {run: digest(f)}:
            raise ValueError("Different image and action references")
        closed[str(f)] = digest(f)
        panel, _ = report.verified(run)
        records.append(panel)
    np.testing.assert_array_equal(data["full_index"], np.concatenate([
        row["full_index"] for row in records
    ]))
    np.testing.assert_array_equal(ids, np.concatenate([row["labels"] for row in records]))
    for part in records:
        np.testing.assert_array_equal(records[0]["columns"], part["columns"])
    au = np.concatenate([abs(v["au"] - v["original_au"][:, None]) for v in records])
    if au.shape[-1] != len(AUS) or not np.isfinite(au).all():
        raise ValueError("Invalid independent action units")
    values = {name: au[:, j].astype(float) for j, name in enumerate(records[0]["columns"])}
    return data, ids, w, y, closed, values


def run(name, tag, dev):
    start = time.perf_counter()
    data, ids, w, y, seals, au = collect(tag, False, dev)
    extra, labels, other_w, other_y, more, values = collect(tag, True, dev)
    for a, b in [(ids, labels), (w, other_w), (y, other_y)]:
        np.testing.assert_array_equal(a, b)
    for k in ("full_index", "blend_labels", "visible"):
        np.testing.assert_array_equal(data[k], extra[k])
    for key in ("Scout", "Dplus"):
        np.testing.assert_array_equal(au[key], values[key])
    au["ScoutEye"] = values["ScoutEye"]
    cols = extra["columns"].tolist()
    for k in ("tracked", "native", "blend"):
        for arm in ("Original", "Dplus", "Scout"):
            left, right = data["columns"].tolist().index(arm), cols.index(arm)
            np.testing.assert_allclose(data[k][:, left], extra[k][:, right], rtol=0, atol=1e-6)
    index = cols.index("ScoutEye")
    for key in movement.CHANNELS:
        data[key] = np.concatenate([data[key], extra[key][:, index:index+1]], axis=1)
    data["columns"] = np.append(data["columns"], "ScoutEye")
    if len(ids) != (384 if dev else 2604):
        raise ValueError("Wrong denominator")
    errors, common, _ = movement.regional(data)
    boot = Paired(ids, w)
    masks = stresses(data)
    results = {}
    for a, b in COMPARISONS:
        results[b + "-" + a] = comparison(data, errors, common, au, masks, boot, a, b)
    dest = c.local(c.BASE / name / "evaluation")
    for path, sha in {**seals, **more}.items():
        check(path, sha)
    dest.parent.mkdir(exist_ok=False)
    dest.mkdir()
    write(dest / "results.json", dict(
        n=len(ids), common=int(common.sum()), results=results,
        units=list(AUS), source="native", controls=COMPARISONS, dev=dev,
    ))
    write(dest / "complete.json", dict(
        sources={**seals, **more}, code=digest(__file__), seconds=time.perf_counter() - start,
        sha256={"results.json": digest(dest / "results.json")},
    ))
    print("Matched", len(ids), "common native", common.sum(), digest(dest / "complete.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", type=c.name)
    parser.add_argument("--tag", type=c.name, default="dpp")
    parser.add_argument("--dev", action="store_true")
    run(**vars(parser.parse_args()))
