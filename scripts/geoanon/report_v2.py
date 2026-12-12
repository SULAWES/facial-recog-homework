"""Compare the frozen A/B/C runs, with matched detection support for landmark errors."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
from inspect_expression import MP, detected, load, measures
from PIL import Image, ImageDraw

from facial_recog.cli.generate_geoanon import digest, save_json
from facial_recog.core.config import load_runtime_config
from facial_recog.preprocessing.face_geometry import (
    MediaPipeFaceLandmarker,
    load_geometry,
    source_image_to_canvas,
)

ROOT = Path("outputs/reports/val")
V1 = ROOT / "geoanon_v1"
V2 = ROOT / "geoanon_v2"
REPORT = V2 / "paired"
RUNS = ("A_v1", "B_random", "C_compatible")
EVALUATORS = ("scratch", "pretrained", "emotieff", "poster", "pyfeat")


def read(path):
    return json.loads(path.read_text())


def errors(source, observed):
    result = {}
    for region in ("inner_brow_lift", "brow", "eye"):
        keys = [region + "_" + side for side in ("L", "R")]
        result[region] = float(np.mean([abs(observed[k] - source[k]) for k in keys]))
    for key in ("corner_lift", "lip_gap"):
        result[key] = abs(observed[key] - source[key])
    return result


def paired_interval(values, groups):
    # Keep repeated photographs of the same identity together across all arms.
    keys, group = np.unique(groups, return_inverse=True)
    sums = np.bincount(group, weights=values)
    counts = np.bincount(group)
    draws = np.random.default_rng(42).integers(len(keys), size=(5000, len(keys)))
    estimates = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return dict(
        delta=float(np.mean(values)),
        ci95=np.percentile(estimates, [2.5, 97.5]).tolist(),
        lower=int((values < 0).sum()),
        higher=int((values > 0).sum()),
        n=len(values),
    )


def selection_stats(plan, bank, cases):
    stats = {}
    costs = {}
    for name, field in [("B_random", "random_proxy"), ("C_compatible", "selected")]:
        picked = []
        for row, case in zip(plan, cases, strict=True):
            proxy = row[field] if field == "random_proxy" else row[field]["proxy"]
            if case["input"] != row["input"] or case["runs"][name]["proxy"] != proxy:
                raise ValueError("Reported proxy differs from frozen assignment")
            candidate = next(c for c in row["candidates"] if c["proxy"] == proxy)
            attrs = bank[proxy]["appearance"]
            source = row["appearance"]
            picked.append(
                dict(
                    **candidate,
                    style_mismatch=int(source["style"] != attrs["style"]),
                    age_mismatch=int(source["age_band"] != attrs["age_band"]),
                    shadow_delta=abs(source["jaw_shadow"] - attrs["jaw_shadow"]),
                )
            )
        costs[name] = np.array([r["cost"] for r in picked])
        stats[name] = {
            k: float(np.mean([r[k] for r in picked]))
            for k in ("cosine", "cost", "geometry", "appearance", "shadow_delta")
        }
        stats[name].update(
            usage=dict(Counter(r["proxy"] for r in picked)),
            max_cosine=max(r["cosine"] for r in picked),
            style_mismatch=sum(r["style_mismatch"] for r in picked),
            age_mismatch=sum(r["age_mismatch"] for r in picked),
        )
    stats["eligible"] = dict(Counter(r["selected"]["eligible"] for r in plan))
    stats["rank"] = dict(Counter(r["selected"]["rank"] for r in plan))
    stats["excluded"] = sum(not c["eligible"] for r in plan for c in r["candidates"])
    stats["excluded_in_top5"] = sum(not c["eligible"] for r in plan for c in r["candidates"][:5])
    stats["gate_changed_draw"] = sum(
        r["selected"]["proxy"] != r["candidates"][r["selected"]["rank"] - 1]["proxy"] for r in plan
    )
    better = costs["C_compatible"] < costs["B_random"]
    stats["lower_cost_than_random"] = {"count": int(better.sum())}
    for metric in ("au_mae", "mean_ecr"):
        delta = np.array(
            [
                case["runs"]["C_compatible"][metric] - case["runs"]["B_random"][metric]
                for case in cases
            ]
        )[better]
        stats["lower_cost_than_random"][metric] = dict(
            lower=int((delta < 0).sum()), higher=int((delta > 0).sum())
        )
    stats["same_proxy"] = sum(r["random_proxy"] == r["selected"]["proxy"] for r in plan)
    stats["age_bands"] = dict(Counter(r["appearance"]["age_band"] for r in bank.values()))
    return stats


def mouth_diagnostics(cases, common):
    # Define extremes on the original only. Keep identical support across all arms.
    rows = [r for i, r in enumerate(cases) if common[i]]
    if not rows:
        return {}
    result = {}
    for feature in ("lip_gap", "corner_lift"):
        ordered = sorted(rows, key=lambda r: r["source"][feature])
        size = max(1, len(rows) // 4)
        for suffix, subset in (("bottom", ordered[:size]), ("top", ordered[-size:])):
            result[f"{feature}_{suffix}"] = {
                "count": len(subset),
                "source": float(np.mean([r["source"][feature] for r in subset])),
                **{
                    name: float(np.mean([r["runs"][name]["observed"][feature] for r in subset]))
                    for name in RUNS
                },
            }
    return result


def compare_sheet(paths, manifests, cfg):
    selection = read(V1 / "selections/selection10.json")["items"]
    tile = 154
    labels = [
        "Source",
        "A proxy",
        "A  v1 random",
        "B proxy",
        "B  v2 random",
        "C proxy",
        "C  v2 compatible",
    ]
    page = Image.new("RGB", (tile * len(labels), 22 + tile * len(selection)), "white")
    draw = ImageDraw.Draw(page)
    for col, label in enumerate(labels):
        draw.text((col * tile + 4, 4), label, fill="black")
    for pos, sample in enumerate(selection):
        i = paths.index(sample["input"])
        path = Path(paths[i])
        geo = load_geometry(Path(cfg["geometry_root"]) / path.with_suffix(".npz"))
        canvas = source_image_to_canvas(load(Path(cfg["original_root"]) / path), geo)
        images = [canvas]
        for name in RUNS:
            item = manifests[name]["items"][i]
            if item["full_index"] != sample["full_index"]:
                raise ValueError("Representative row differs from v1")
            bank = "geoanon_v1" if name == RUNS[0] else "geoanon_v2"
            images.append(
                load(Path("data/processed") / bank / "proxies" / (item["proxy"] + ".png"))
            )
            images.append(load(REPORT / "inputs" / name / item["output"]))
        for col, image in enumerate(images):
            thumb = Image.fromarray(image).resize((tile, tile), Image.Resampling.LANCZOS)
            page.paste(thumb, (col * tile, 22 + pos * tile))
    page.save(REPORT / "comparison.jpg", quality=95)


def main():
    completion = read(REPORT / "completion.json")
    old = read(V1 / "paired/completion.json")
    if (
        completion["sample_order_sha256"] != old["sample_order_sha256"]
        or completion["threshold"] != old["threshold"]
        or completion["summary_sha256"] != digest(REPORT / "summary.csv")
    ):
        raise ValueError("Unverified paired report")
    cfg = load_runtime_config(REPORT / "joint.yaml", "joint_eval")["data"]
    manifests = {r: read(REPORT / "inputs" / r / "manifest.json") for r in RUNS}
    plan = read(V2 / "plan50.json")["items"]
    if digest(V2 / "plan50.json") != manifests["C_compatible"]["plan_sha256"]:
        raise ValueError("Plan changed after generation")
    paths = [r["input"] for r in plan]
    groups = np.array([Path(p).parent.name for p in paths])
    bank_path = Path("data/processed/geoanon_v2/proxies/manifest.json")
    if digest(bank_path) != manifests["C_compatible"]["bank_sha256"]:
        raise ValueError("Proxy bank changed after generation")
    bank = {r["proxy"]: r for r in read(bank_path)["items"]}
    metrics = {name: {} for name in RUNS}
    for file, old_key, key in [
        ("joint.npz", "geoanon_null_cosine", "A_v1_cosine"),
        ("au.npz", "geoanon_null_prediction", "A_v1_prediction"),
    ]:
        with np.load(V1 / "paired" / file) as ref, np.load(REPORT / file) as data:
            np.testing.assert_array_equal(data["paths"], paths)
            np.testing.assert_array_equal(ref["paths"], paths)
            np.testing.assert_allclose(ref[old_key], data[key], atol=1e-5)
            for name in RUNS:
                if file == "joint.npz":
                    metrics[name]["tar"] = (
                        data[name + "_cosine"] >= completion["threshold"]
                    ).astype(float)
                    metrics[name]["cosine"] = data[name + "_cosine"]
                else:
                    delta = np.abs(data[name + "_prediction"] - data["target_au"])
                    metrics[name]["au_mae"] = delta.mean(axis=1)
                    metrics[name]["upper_au_mae"] = delta[:, :5].mean(axis=1)
    with np.load(ROOT / "m3_external_v2/predictions/pins_val.npz") as ref:
        indices = [r["full_index"] for r in plan]
        np.testing.assert_array_equal(ref["paths"][indices], paths)
        for name in RUNS:
            with np.load(REPORT / "predictions" / (name + ".npz")) as pred:
                acc = []
                for model in EVALUATORS:
                    key = model + "_fer"
                    cls = pred[key].argmax(1)
                    if name == "A_v1":
                        with np.load(V1 / "paired/predictions/geoanon_null.npz") as prior:
                            np.testing.assert_array_equal(prior[key].argmax(1), cls)
                    acc.append(cls == ref[key][indices].argmax(1))
                metrics[name]["mean_ecr"] = np.mean(acc, axis=0)
    det_cfg = load_runtime_config("configs/preprocess/face_geometry.yaml", "face_geometry")
    detection = read(REPORT / "five_m3_redetected.json")["results"]
    cases = []
    with MediaPipeFaceLandmarker(
        det_cfg["model_asset"],
        min_face_detection_confidence=det_cfg["min_face_detection_confidence"],
        min_face_presence_confidence=det_cfg["min_face_presence_confidence"],
    ) as detector:
        for i, path in enumerate(paths):
            geo = load_geometry(Path(cfg["geometry_root"]) / Path(path).with_suffix(".npz"))
            source = measures(geo.landmarks[:, :2], MP)
            row = dict(input=path, source=source, runs={})
            cases.append(row)
            for name in RUNS:
                item = manifests[name]["items"][i]
                image = REPORT / "inputs" / name / item["output"]
                if item["input"] != path or item["png_sha256"] != digest(image):
                    raise ValueError("Final PNG mismatch")
                points = detected(detector, load(image))
                if (points is not None) != (i in detection[name]["redetected"]["indices"]):
                    raise ValueError("Inconsistent redetection")
                values = {k: float(arr[i]) for k, arr in metrics[name].items()}
                record = dict(proxy=item["proxy"], proxy_seed=item["proxy_seed"], **values)
                if points is None:
                    record["failure"] = "no_face"
                else:
                    xy = (points + 0.5) * geo.source_size / geo.canvas_size - 0.5
                    observed = measures(xy, MP)
                    record.update(observed=observed, errors=errors(source, observed))
                row["runs"][name] = record
    common = np.array([all("errors" in r for r in row["runs"].values()) for row in cases])
    for name in RUNS:
        for k in ("inner_brow_lift", "brow", "eye", "corner_lift", "lip_gap"):
            metrics[name][k] = np.array(
                [row["runs"][name].get("errors", {}).get(k, np.nan) for row in cases]
            )
            metrics[name][k][~common] = np.nan
    paired = {}
    for name in RUNS[:2]:
        paired[name] = {}
        for key in metrics[name]:
            delta = metrics["C_compatible"][key] - metrics[name][key]
            keep = np.isfinite(delta)
            if keep.any():
                paired[name][key] = paired_interval(delta[keep], groups[keep])
    means = {
        k: {m: float(np.nanmean(v)) if np.isfinite(v).any() else None for m, v in data.items()}
        for k, data in metrics.items()
    }
    save_json(
        REPORT / "diagnostic.json",
        dict(
            selection=selection_stats(plan, bank, cases),
            identities=len(set(groups)),
            common_landmarks=int(common.sum()),
            means=means,
            c_minus=paired,
            mouth=mouth_diagnostics(cases, common),
            cases=cases,
        ),
    )
    compare_sheet(paths, manifests, cfg)


if __name__ == "__main__":
    main()
