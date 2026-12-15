"""Post-seal error analysis. Persist aggregate counts only, never subject identifiers."""

import argparse
import csv

import numpy as np

from ..anon import contract as c
from ..anon import four
from ..evaluate import CLASSES, TAU
from ..motion_metrics import Paired, estimate, transitions
from ..protocol import digest, read, write
from . import movement, report, sources


def exposure(labels, proxies, hit):
    """Pair counts exclude self-pairs. Keep same-subject and other-subject risks distinct."""
    ids, index = np.unique(labels, return_inverse=True)
    if not np.isin(proxies, np.arange(64)).all() or len(index) != len(proxies):
        raise ValueError("Unknown proxy or identity mismatch")
    counts = np.zeros((len(ids), 64), np.int64)
    np.add.at(counts, (index, proxies), 1)
    people, uses = counts.sum(1), counts.sum(0)
    leaked = np.bincount(index, weights=hit) / people

    def pairs(x):
        return int((x * (x - 1) // 2).sum())

    same = pairs(people)
    both = pairs(counts)
    other = pairs(people.sum()) - same
    overlap = pairs(uses) - both
    return dict(
        subjects=len(ids), at_least_half=int((leaked >= 0.50).sum()),
        highest_tar=float(leaked.max()), median_tar=float(np.median(leaked)),
        proxies=int((uses > 0).sum()), largest=int(uses.max()),
        effective=float(1 / np.square(uses / len(index)).sum()),
        same=dict(pairs=same, repeat=both, fraction=both / same if same else None),
        other=dict(pairs=other, repeat=overlap, fraction=overlap / other if other else None),
    )


def profile(five):
    axis = five[:, 1] - five[:, 0]
    separation = (axis * axis).sum(1)
    if not np.isfinite(five).all() or (separation < 1e-6).any():
        raise ValueError("Malformed source landmarks")
    offset = five[:, 2] - five[:, :2].mean(1)
    yaw = np.abs((offset * axis).sum(1)) / separation
    return yaw >= np.quantile(yaw, 0.9)


def budget(traces):
    """Actual production work, including expanded renders. Not a substitute for rerendering."""
    mode = traces[0]["mode"]
    if any(t["mode"] != mode for t in traces):
        raise ValueError("Inconsistent rendering modes")
    adapted = np.array([t["adapted"] for t in traces])
    attempts = np.array([t["attempted"] for t in traces])
    extra = np.array([t["expanded"] for t in traces], bool)
    fixed = mode in ("standard", "refined")
    expected = np.full(len(traces), 16) if fixed else 2 + 2 * extra
    revised = (adapted == expected + 1) & (mode in ("refined", "scout_eye"))
    np.testing.assert_array_equal(adapted, expected + revised)
    np.testing.assert_array_equal(attempts, expected * (1 if fixed else 2))
    pair = {"refined": ("Balanced", "Refined"), "scout_eye": ("Scout", "ScoutEye")}.get(mode)
    if pair:
        parents = np.array([t["choices"][pair[0]] for t in traces])
        slots = np.array([t["choices"][pair[1]] for t in traces])
        if ((slots != parents) & (slots != expected)).any():
            raise ValueError("An eye correction must keep the original proxy slot or retry it")
    else:
        parents = slots = np.array([next(iter(t["choices"].values())) for t in traces])
    if ((parents < 0).any() or (parents >= expected).any() or (slots >= adapted).any()
            or (fixed and extra.any())):
        raise ValueError("Invalid selected slot or expansion")
    ms = np.asarray([t["seconds"] for t in traces]) * 1000
    records = [z for t in traces for z in t["proposals"]]
    if any(len(t["proposals"]) != t["adapted"] for t in traces):
        raise ValueError("Incorrect final count")
    return dict(
        n=len(traces), attempts=float(attempts.mean()), adapted=float(adapted.mean()),
        extra=int(extra.sum()), rate=float(extra.mean()),
        # A retry at slot 4 can still belong to a proxy from the *first* batch.
        extra_selected=int((extra & (parents >= 2)).sum()),
        corrections=int(revised.sum()), accepted=int((slots == expected).sum()),
        proposals=len(records), untracked=sum(not t["independent"]["tracked"] for t in records),
        repairs=sum(bool(t["repair"] or t["map_fallback"]) for t in records),
        mean_ms=float(ms.mean()), p50_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)),
        seconds=float(ms.sum() / 1000), peak_mib=max(t["peak_bytes"] for t in traces) / 2**20,
    )


def selected(items):
    """Coverage is visibility within the original eye hull, not proof of an intact eye."""
    eyes = [[v for v in r["eyes"] if v["visible"] >= 16] for r in items]
    return dict(
        supported=sum(bool(v) for v in eyes),
        any_filled=sum(any(t["filled"] for t in v) for v in eyes),
        half_filled=sum(any(t["filled"] * 2 >= t["visible"] for t in v) for v in eyes),
        large_gap=sum(r["local"]["eye_gap"] > 0.45 for r in items),
        fallbacks=sum(r["independent"]["fallback"] for r in items),
        untracked=sum(not r["independent"]["tracked"] for r in items),
        mean_gap=float(np.mean([r["gap"] for r in items])),
        low_presence=sum(r["local"]["presence"] < 0.6 for r in items),
    )


def groups(data, motion, rows, labels):
    """Unweighted, matched full-Val differences for each source class and the profile tail."""
    names = data["columns"].tolist()
    np.testing.assert_array_equal(data["labels"], labels)
    np.testing.assert_array_equal(data["full_index"], motion["full_index"])
    y, pred = data["original_classes"][:, 0], data["pred_cls"][:, :, 0]
    boot = Paired(labels, np.ones(len(y)))
    side = profile(np.asarray([r["five"] for r in rows]))
    masks = {k: y == i for i, k in enumerate(CLASSES)}
    masks.update(profile=side, other=~side, all=np.ones(len(y), bool))
    error, _, _ = movement.regional(motion)
    order = [motion["columns"].tolist().index(k) for k in names]
    vals = dict(
        tar=data["cosine"] >= TAU, ecr=pred == y[:, None],
        au=np.abs(data["au"] - data["original_au"][:, None]).mean(2),
    )
    vals["joint"] = vals["ecr"] & ~vals["tar"] & ~data["top1_hit"]
    for key in ("EAR", "iris", "brows", "nose", "mouth", "opening"):
        vals[key] = error["fixed." + key][:, order]
    output = {}
    for mask_name, mask in masks.items():
        by_arm = {}
        for j, name in enumerate(names):
            counts = transitions(y, pred[:, 0], pred[:, j], mask)
            a, b = vals["joint"][:, [0, j]].T
            by_arm[name] = dict(
                **counts, joint_rescued=int((mask & ~a & b).sum()),
                joint_lost=int((mask & a & ~b).sum()), metrics={},
            )
        for field, matrix in vals.items():
            old = boot.ratio(matrix[:, 0], mask)
            for j, name in enumerate(names):
                value = boot.ratio(matrix[:, j], mask)
                by_arm[name]["metrics"][field] = dict(
                    value=estimate(value), change=estimate(value - old)
                )
        output[mask_name] = by_arm
    return output


def read_all(full_run, rows):
    lock = read(c.BASE / full_run / "frozen.json")
    if not lock["prior"] or lock["n"] != 2220:
        raise ValueError("Expected the final cohort")
    names = ["Dplus", *lock["arms"]]
    samples = {k: [] for k in names}
    samples["Dplus"] = [t["proposals"][t["choice"]["slot"]] for t in rows]
    runs, data, seals = {}, [], {}
    for key in (lock["prior"], full_run):
        part, _ = report.verified(key)
        np.testing.assert_array_equal(part["columns"], names)
        data.append(part)
        seals[key] = digest(c.BASE / key / "evaluation/completion.json")
        for exp in read(c.BASE / key / "frozen.json")["runs"]:
            entries = four.rows(exp)
            np.testing.assert_array_equal(part["full_index"], [r["full_index"] for r in entries])
            runs.setdefault(entries[0]["mode"], []).extend(entries)
            if entries[0]["mode"] == "refined":
                plain = runs.setdefault("standard", [])
                for t in entries:
                    plain.append(dict(
                        mode="standard", attempted=16, adapted=16, expanded=False,
                        choices={"Balanced": t["choices"]["Balanced"]},
                        proposals=t["proposals"][:16], **t["standard"],
                    ))
            for entry in entries:
                for name, slot in entry["choices"].items():
                    samples[name].append(entry["proposals"][slot])
    if any(len(v) != 2604 for v in runs.values()):
        raise ValueError("Incomplete budget audit")
    panel = {
        k: np.concatenate([t[k] for t in data])
        for k in (*report.FIXED, *report.OUT, "full_index")
    }
    panel["columns"] = np.asarray(names)
    np.testing.assert_array_equal(panel["paths"], [r["input"] for r in rows])
    np.testing.assert_array_equal(np.sort(panel["full_index"]), np.arange(2604))
    for j, arm in enumerate(names):
        np.testing.assert_array_equal(
            panel["png_sha256"][:, j], [r["sha256"] for r in samples[arm]]
        )
    return runs, samples, panel, seals


def table(dest, results):
    with (dest / "groups.csv").open("x") as f:
        writer = csv.writer(f)
        counts = ("n", "before", "after", "rescued", "lost", "joint_rescued", "joint_lost")
        writer.writerow(["group", "arm", *counts, "metric", "mean", "delta", "lo", "hi"])
        for group, arms in results["groups"].items():
            for arm, vals in arms.items():
                for k, v in vals["metrics"].items():
                    writer.writerow([
                        group, arm, *(vals[c] for c in counts), k, v["value"]["mean"],
                        v["change"]["mean"], *(v["change"]["ci95"] or ["", ""]),
                    ])
    for key in ("budgets", "selected", "exposure"):
        data = results[key]
        with (dest / (key + ".csv")).open("x") as f:
            writer = csv.writer(f)
            for j, (k, values) in enumerate(data.items()):
                fields = {}
                for a, b in values.items():
                    if isinstance(b, dict):
                        fields.update({a + "." + sub: v for sub, v in b.items()})
                    else:
                        fields[a] = b
                if not j:
                    writer.writerow(["method", *fields])
                writer.writerow([k, *fields.values()])


def main(name, run, parts):
    _, rows = sources.rows()
    runs, samples, panel, seals = read_all(run, rows)
    stamps = {}
    for part, exp in zip(parts, seals, strict=True):
        path = c.BASE / part / "evaluation/complete.json"
        if read(path)["seal"] != {exp: seals[exp]}:
            raise ValueError("Local actions do not correspond to this panel")
        stamps[part] = digest(path)
    motion, labels, weights, _ = movement.matched("dpp_act_base", parts)
    np.testing.assert_array_equal(weights, np.ones(2604))
    old = np.array([r["proxy"] for r in samples["Dplus"]])
    results = dict(
        budgets={k: budget(v) for k, v in runs.items()},
        selected={k: selected(v) for k, v in samples.items() if k != "Dplus"},
        groups=groups(panel, motion, rows, labels), exposure={},
    )
    for j, (k, v) in enumerate(samples.items()):
        proxies = np.array([r["proxy"] for r in v])
        if k == "Same":
            np.testing.assert_array_equal(proxies, old)
        risk = exposure(labels, proxies, panel["cosine"][:, j] >= TAU)
        results["exposure"][k] = dict(**risk, swapped=int((proxies != old).sum()))
    dest = c.local(c.BASE / name / "evaluation")
    dest.parent.mkdir(exist_ok=False)
    dest.mkdir(exist_ok=False)
    write(dest / "results.json", results)
    table(dest, results)
    write(dest / "complete.json", dict(
        code=digest(__file__), scores=seals, parts=stamps,
        sha256={p.name: digest(p) for p in dest.iterdir()},
    ))
    print("Budgets", results["budgets"])
    print("Sealed", digest(dest / "complete.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", type=c.name)
    parser.add_argument("run", type=c.name)
    parser.add_argument("parts", nargs=2, type=c.name)
    config = parser.parse_args()
    main(config.name, config.run, config.parts)
